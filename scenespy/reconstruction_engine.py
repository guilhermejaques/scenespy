"""Visual search and edit reconstruction primitives.

The engine is deliberately independent from Qt.  It builds a reusable,
low-resolution visual index and uses temporal continuity to distinguish real
matches from visually similar isolated frames.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import shared as runtime_shared
from .semantic_engine import (SEMANTIC_MODEL_VERSION, PoseSemanticEncoder,
                              SemanticEncoder, pose_semantic_model_available,
                              semantic_model_available)
from .shared import (CREATE_NO_WINDOW, external_process_env, ffmpeg_path,
                     ffprobe_path,
                     register_child_process, run_hidden_cancelable,
                     unregister_child_process)


INDEX_VERSION = 10
SAMPLE_WIDTH = 160
SAMPLE_HEIGHT = 90


@dataclass(frozen=True)
class VisualMatch:
    reference_seconds: float
    source_seconds: float
    similarity: float
    mirrored: bool = False


@dataclass(frozen=True)
class ReconstructionSegment:
    reference_start: float
    reference_end: float
    source_start: float | None
    source_end: float | None
    confidence: float
    matched: bool
    mirrored: bool = False


@dataclass(frozen=True)
class VideoTiming:
    fps: float
    duration: float
    total_frames: int
    width: int = 0
    height: int = 0
    has_audio: bool = False
    audio_tracks: int = 0


def _read_exact(stream, size):
    chunks = []
    remaining = int(size)
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _parse_rate(value):
    text = str(value or "").strip()
    if not text or text in {"0/0", "N/A"}:
        return 0.0
    try:
        return float(Fraction(text))
    except (ValueError, ZeroDivisionError):
        return 0.0


IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def _read_image(path):
    """Read image paths reliably on Windows, including Unicode names."""
    filename = os.fspath(path)
    try:
        encoded = np.fromfile(filename, dtype=np.uint8)
        if encoded.size:
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is not None:
                return image
    except (OSError, ValueError):
        pass
    return cv2.imread(filename, cv2.IMREAD_COLOR)


def probe_video_timing(path):
    command = [
        ffprobe_path(),
        "-v", "error",
        "-show_entries", (
            "stream=codec_type,avg_frame_rate,r_frame_rate,nb_frames,width,height,duration:"
            "format=duration"),
        "-of", "json", str(path),
    ]
    completed = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL, env=external_process_env(),
        creationflags=CREATE_NO_WINDOW, check=False)
    if completed.returncode:
        raise RuntimeError(completed.stderr.decode(errors="replace").strip() or
                           "FFprobe could not inspect the video")
    payload = json.loads(completed.stdout.decode("utf-8"))
    streams = payload.get("streams") or []
    stream = next((item for item in streams
                   if item.get("codec_type") == "video"), {})
    fps = (_parse_rate(stream.get("avg_frame_rate")) or
           _parse_rate(stream.get("r_frame_rate")))
    duration_value = ((payload.get("format") or {}).get("duration") or
                      stream.get("duration") or 0.0)
    try:
        duration = float(duration_value)
    except (TypeError, ValueError):
        duration = 0.0
    try:
        total_frames = int(stream.get("nb_frames") or 0)
    except (TypeError, ValueError):
        total_frames = 0
    if total_frames <= 0 and fps > 0 and duration > 0:
        total_frames = int(round(duration * fps))
    if fps <= 0 or duration <= 0:
        raise RuntimeError("The video has invalid timing information")
    audio_track_count = sum(
        item.get("codec_type") == "audio" for item in streams)
    return VideoTiming(
        fps, duration, max(1, total_frames),
        int(stream.get("width") or 0), int(stream.get("height") or 0),
        audio_track_count > 0, audio_track_count)


def _structural_descriptor(gray):
    gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    normalized = gray.astype(np.float32) / 255.0
    dct = cv2.dct(normalized)[:12, :12].reshape(-1)[1:]
    gx = cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.magnitude(gx, gy)
    projections = np.concatenate((
        cv2.resize(edge.mean(axis=0)[None, :], (32, 1)).reshape(-1),
        cv2.resize(edge.mean(axis=1)[:, None], (1, 18)).reshape(-1),
    ))
    descriptor = np.concatenate((dct, projections)).astype(np.float32)
    descriptor -= descriptor.mean()
    norm = float(np.linalg.norm(descriptor))
    if norm > 1e-8:
        descriptor /= norm
    return descriptor


def frame_descriptor(frame):
    """Return a compact, overlay-resistant structural descriptor.

    Color is intentionally discarded. Multiple views prevent a subtitle,
    corner watermark or letterbox from dominating the comparison while the
    full view still helps when the edit itself is cropped or zoomed.
    """
    if frame is None or not getattr(frame, "size", 0):
        raise ValueError("A non-empty image is required")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    height, width = gray.shape[:2]
    borderless = gray[
        int(height * .06):max(int(height * .94), int(height * .06) + 1),
        int(width * .04):max(int(width * .96), int(width * .04) + 1),
    ]
    safe_center = gray[
        int(height * .14):max(int(height * .78), int(height * .14) + 1),
        int(width * .10):max(int(width * .90), int(width * .10) + 1),
    ]
    views = [gray, borderless, safe_center]
    # Cross-scale windows let a tight crop in an edit match the corresponding
    # smaller region of a wide source shot.  Anchors cover off-centre crops;
    # descriptor comparison is cross-view rather than position-locked.
    crop_fraction = .62
    crop_height = max(8, round(height * crop_fraction))
    crop_width = max(8, round(width * crop_fraction))
    for y_ratio in (0.0, .5, 1.0):
        top = round((height - crop_height) * y_ratio)
        for x_ratio in (0.0, .5, 1.0):
            left = round((width - crop_width) * x_ratio)
            views.append(gray[
                top:top + crop_height, left:left + crop_width])
    descriptors = [_structural_descriptor(view) for view in views]
    descriptors.extend(
        _structural_descriptor(cv2.flip(view, 1)) for view in views)
    return np.stack(descriptors).astype(np.float32)


@lru_cache(maxsize=1)
def _descriptor_signature():
    """Fingerprint descriptor behavior so stale indexes cannot be reused."""
    y, x = np.indices((96, 160), dtype=np.uint16)
    fixture = np.stack((
        (x * 7 + y * 3) % 256,
        (x * 5 + y * 11 + (x // 9) * 17) % 256,
        (x * 13 + y * 2 + (y // 7) * 29) % 256,
    ), axis=2).astype(np.uint8)
    # Quantization removes harmless last-bit differences from OpenCV's
    # parallel floating-point reductions while preserving algorithm changes.
    descriptor = np.rint(frame_descriptor(fixture) * 10_000).astype(np.int16)
    return hashlib.sha256(
        np.ascontiguousarray(descriptor).tobytes()).hexdigest()[:20]


def descriptor_similarity(left, right):
    """Fuse full and protected views without weakening a clean full match."""
    left = np.asarray(left, dtype=np.float32).reshape(len(left), -1)
    right = np.asarray(right, dtype=np.float32).reshape(len(right), -1)
    cross = float(np.max(left @ right.T))
    aligned = np.einsum("vd,vd->v", left[:3], right[:3])
    protected = .30 * aligned[0] + .25 * aligned[1] + .45 * aligned[2]
    return float(max(cross, aligned[0], protected))


def _pose_descriptor(frame, pose_model):
    """Return visible body landmarks or None when no reliable pose exists."""
    if frame is None or not getattr(frame, "size", 0) or pose_model is None:
        return None
    try:
        result = pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    except Exception:
        return None
    if not result.pose_landmarks:
        return None
    landmarks = np.asarray([
        (item.x, item.y, item.visibility)
        for item in result.pose_landmarks.landmark], dtype=np.float32)
    # Face details are irrelevant to body configuration and destabilize the
    # metric under identity/expression changes. Keep shoulders through feet.
    body = landmarks[11:33]
    return body if np.sum(body[:, 2] >= .35) >= 5 else None


def _pose_similarity(left, right):
    """Compare body geometry invariant to position, scale and camera roll."""
    if left is None or right is None:
        return 0.0
    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    visible = (left[:, 2] >= .35) & (right[:, 2] >= .35)
    # Body array starts at landmark 11; positions 14..21 are knees, ankles,
    # heels and feet.  Without shared lower-body evidence, a torso-only match
    # cannot support a whole-body pose query.
    lower_body = visible[14:22]
    if np.sum(visible) < 8 or np.sum(lower_body) < 2:
        return 0.0
    weights = np.minimum(left[visible, 2], right[visible, 2])
    best = 0.0
    for mirrored in (False, True):
        first = left[visible, :2].copy()
        second = right[visible, :2].copy()
        if mirrored:
            first[:, 0] = 1.0 - first[:, 0]
        first -= np.average(first, axis=0, weights=weights)
        second -= np.average(second, axis=0, weights=weights)
        first_scale = np.sqrt(np.average(
            np.sum(first * first, axis=1), weights=weights))
        second_scale = np.sqrt(np.average(
            np.sum(second * second, axis=1), weights=weights))
        if first_scale <= 1e-6 or second_scale <= 1e-6:
            continue
        first /= first_scale
        second /= second_scale
        # Weighted orthogonal Procrustes alignment removes camera roll while
        # preserving the articulated geometry.  Reflection is evaluated
        # explicitly above so the fitted transform remains a proper rotation.
        covariance = first.T @ (second * weights[:, None])
        try:
            u, _singular, vt = np.linalg.svd(covariance)
        except np.linalg.LinAlgError:
            continue
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            u[:, -1] *= -1
            rotation = u @ vt
        first = first @ rotation
        error = np.sqrt(np.average(
            np.sum((first - second) ** 2, axis=1), weights=weights))
        best = max(best, float(np.exp(-2.5 * error)))
    return best


def _pairwise_descriptor_scores(reference, source):
    if not len(reference) or not len(source):
        return np.empty((len(reference), len(source)), dtype=np.float32)
    views = np.einsum("nvd,mwd->nmvw", reference, source)
    cross = np.max(views, axis=(2, 3))
    aligned = np.einsum(
        "nvd,mvd->nmv", reference[:, :3], source[:, :3])
    protected = (.30 * aligned[:, :, 0] + .25 * aligned[:, :, 1] +
                 .45 * aligned[:, :, 2])
    return np.maximum.reduce((cross, aligned[:, :, 0], protected)).astype(
        np.float32)


def _confirmed_boundary_index(scores, entering, threshold=.78,
                              confirmation_frames=3):
    values = np.asarray(scores, dtype=np.float32)
    confirmed = values >= float(threshold)
    width = max(1, int(confirmation_frames))
    if len(values) < width:
        return None
    runs = np.convolve(confirmed.astype(np.int16), np.ones(width, dtype=np.int16),
                       mode="valid") == width
    indices = np.flatnonzero(runs)
    if not len(indices):
        return None
    if entering:
        return int(indices[0])
    return int(indices[-1] + width)


def _sample_frames(path, interval_seconds, stop_cb=None,
                   output_width=SAMPLE_WIDTH, output_height=SAMPLE_HEIGHT):
    native_cadence = interval_seconds is None
    interval = None if native_cadence else max(0.05, float(interval_seconds))
    timing = probe_video_timing(path)
    output_width = max(16, int(output_width))
    output_height = max(16, int(output_height))
    frame_size = output_width * output_height * 3
    filters = []
    if not native_cadence:
        filters.append(f"fps=1/{interval:.9f}")
    filters.extend((
        f"scale={output_width}:{output_height}:force_original_aspect_ratio=decrease",
        f"pad={output_width}:{output_height}:(ow-iw)/2:(oh-ih)/2:black",
    ))
    command = [
        ffmpeg_path(), "-v", "error", "-i", str(path),
        "-vf", ",".join(filters),
        "-an", "-sn", "-dn", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL, env=external_process_env(),
        creationflags=CREATE_NO_WINDOW)
    register_child_process(process)
    index = 0
    try:
        while True:
            if stop_cb and stop_cb():
                process.terminate()
                break
            raw = _read_exact(process.stdout, frame_size)
            if len(raw) != frame_size:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(
                output_height, output_width, 3)
            # FFmpeg's fps filter selects the native frame nearest the centre
            # of each sampling window.  Store that frame's approximate PTS,
            # not the window's left edge or centre: at a hard cut even half a
            # native frame can seek into the following shot during rendering.
            seconds = (index / timing.fps if native_cadence else max(
                0.0, (index + .5) * interval - .5 / timing.fps))
            yield seconds, frame
            index += 1
        return_code = process.wait()
        if return_code and not (stop_cb and stop_cb()):
            error = process.stderr.read().decode(errors="replace").strip()
            raise RuntimeError(error or "FFmpeg could not sample the video")
    finally:
        unregister_child_process(process)
        for stream in (process.stdout, process.stderr):
            try:
                stream.close()
            except Exception:
                pass
        if process.poll() is None:
            process.kill()
            process.wait()


def _window_descriptors(path, start_seconds, duration_seconds, output_fps,
                        stop_cb=None):
    """Decode a short bounded window at a common comparison cadence."""
    start = max(0.0, float(start_seconds))
    duration = max(0.05, float(duration_seconds))
    rate = max(1.0, float(output_fps))
    frame_size = SAMPLE_WIDTH * SAMPLE_HEIGHT * 3
    command = [
        ffmpeg_path(), "-v", "error", "-ss", f"{start:.9f}",
        "-i", str(path), "-t", f"{duration:.9f}",
        "-vf", (
            f"fps={rate:.9f},"
            f"scale={SAMPLE_WIDTH}:{SAMPLE_HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={SAMPLE_WIDTH}:{SAMPLE_HEIGHT}:(ow-iw)/2:(oh-ih)/2:black"
        ),
        "-an", "-sn", "-dn", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL, env=external_process_env(),
        creationflags=CREATE_NO_WINDOW)
    register_child_process(process)
    descriptors = []
    try:
        while True:
            if stop_cb and stop_cb():
                process.terminate()
                break
            raw = _read_exact(process.stdout, frame_size)
            if len(raw) != frame_size:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(
                SAMPLE_HEIGHT, SAMPLE_WIDTH, 3)
            descriptors.append(frame_descriptor(frame))
        return_code = process.wait()
        if return_code and not (stop_cb and stop_cb()):
            error = process.stderr.read().decode(errors="replace").strip()
            raise RuntimeError(error or "FFmpeg could not decode a refinement window")
    finally:
        unregister_child_process(process)
        for stream in (process.stdout, process.stderr):
            try:
                stream.close()
            except Exception:
                pass
        if process.poll() is None:
            process.kill()
            process.wait()
    if not descriptors:
        return np.empty((0, 3, 0), dtype=np.float32)
    return np.stack(descriptors).astype(np.float32)


def _source_identity(path):
    resolved = Path(path).resolve()
    stat = resolved.stat()
    payload = (
        f"{resolved}|{stat.st_size}|{stat.st_mtime_ns}|{INDEX_VERSION}|"
        f"{_descriptor_signature()}")
    return hashlib.sha256(payload.encode("utf-8", "surrogatepass")).hexdigest()


def _percentile_ranks(values):
    """Return stable empirical ranks in (0, 1] for a one-dimensional row."""
    values = np.asarray(values)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float32)
    ranks[order] = (
        np.arange(1, len(values) + 1, dtype=np.float32) /
        max(1, len(values)))
    return ranks


def _semantic_reference_consensus(group_scores):
    """Calibrate independent reference support against the source video.

    Multiple inputs represent repeated observations of one requested concept.
    A source moment therefore needs support from a majority of those inputs;
    the strongest reference alone may not manufacture a result.
    """
    group_scores = np.asarray(group_scores, dtype=np.float32)
    if group_scores.ndim != 2 or not group_scores.size:
        return (np.empty_like(group_scores, dtype=bool),
                np.empty(0, dtype=np.int16), 1)
    support = np.zeros_like(group_scores, dtype=bool)
    for index, row in enumerate(group_scores):
        ranks = _percentile_ranks(row)
        median = float(np.median(row))
        mad = float(np.median(np.abs(row - median)))
        robust_sigma = max(1.4826 * mad, 1e-4)
        robust_z = (row - median) / robust_sigma
        support[index] = (ranks >= .94) & (robust_z >= .75)
    reference_count = len(group_scores)
    required = (1 if reference_count == 1 else
                max(2, int(np.ceil(reference_count * .60))))
    return support, np.sum(support, axis=0).astype(np.int16), required


class ReconstructionEngine:
    def __init__(self, source, sample_interval=1.0, cache_dir=None,
                 stop_cb=None, progress_cb=None, preview_cb=None,
                 preview_size=None, acceleration="cpu"):
        self.source = str(Path(source).resolve())
        self.sample_interval = max(0.1, float(sample_interval))
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else None
        self.stop_cb = stop_cb
        self.progress_cb = progress_cb
        self.preview_cb = preview_cb
        self.preview_size = tuple(preview_size or (SAMPLE_WIDTH, SAMPLE_HEIGHT))
        self.acceleration = str(acceleration or "cpu")
        self.source_times = np.empty(0, dtype=np.float64)
        self.source_descriptors = np.empty((0, 0), dtype=np.float32)

    def _cache_path(self):
        if not self.cache_dir:
            return None
        key = _source_identity(self.source)
        cadence = f"{self.sample_interval:.6f}".rstrip("0").rstrip(".")
        cadence = cadence.replace(".", "p")
        return self.cache_dir / f"reconstruction-{key}-{cadence}s.npz"

    def _pose_cache_path(self):
        if not self.cache_dir:
            return None
        key = _source_identity(self.source)
        cadence = f"{self.sample_interval:.6f}".rstrip("0").rstrip(".")
        cadence = cadence.replace(".", "p")
        return self.cache_dir / f"pose-{key}-{cadence}s-v2-640x360.npz"

    def _semantic_cache_path(self):
        if not self.cache_dir:
            return None
        key = _source_identity(self.source)
        cadence = f"{self.sample_interval:.6f}".rstrip("0").rstrip(".")
        cadence = cadence.replace(".", "p")
        return self.cache_dir / (
            f"semantic-{key}-{cadence}s-{SEMANTIC_MODEL_VERSION}.npz")

    def _source_semantic_embeddings(self, encoder):
        """Load/build a compact semantic index aligned with source_times."""
        cache = self._semantic_cache_path()
        if cache and cache.is_file():
            try:
                data = np.load(cache, allow_pickle=False)
                values = data["embeddings"].astype(np.float32)
                if len(values) == len(self.source_times):
                    if self.progress_cb:
                        self.progress_cb({
                            "stage": "scene_semantic_cached",
                            "current": len(values), "total": len(values),
                        })
                    return values
            except Exception:
                pass
        frames = []
        chunks = []
        processed = 0
        for _seconds, frame in _sample_frames(
                self.source, self.sample_interval, self.stop_cb, 320, 180):
            frames.append(frame.copy())
            if len(frames) >= encoder.batch_size:
                encoded = encoder.encode(frames, stop_cb=self.stop_cb)
                if not len(encoded):
                    return np.empty((0, 0), dtype=np.float32)
                chunks.append(encoded)
                processed += len(encoded)
                frames.clear()
                if self.progress_cb:
                    self.progress_cb({
                        "stage": "scene_semantic_index",
                        "current": processed,
                        "total": len(self.source_times),
                    })
            if self.stop_cb and self.stop_cb():
                return np.empty((0, 0), dtype=np.float32)
        if frames:
            encoded = encoder.encode(frames, stop_cb=self.stop_cb)
            if len(encoded):
                chunks.append(encoded)
                processed += len(encoded)
        values = (np.concatenate(chunks).astype(np.float32, copy=False)
                  if chunks else np.empty((0, 0), dtype=np.float32))
        if self.progress_cb:
            self.progress_cb({
                "stage": "scene_semantic_index", "current": processed,
                "total": len(self.source_times),
            })
        if len(values) != len(self.source_times):
            return np.empty((0, 0), dtype=np.float32)
        if cache:
            temporary = cache.with_suffix(".tmp.npz")
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    temporary, embeddings=values.astype(np.float16),
                    version=SEMANTIC_MODEL_VERSION)
                os.replace(temporary, cache)
            except OSError:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
        return values

    def _scene_context_bounds(self, center, start, end, timing):
        """Clamp temporal handles to the visual shot containing ``center``."""
        runtime = runtime_shared._ensure_scenedetect()
        if runtime is None or (self.stop_cb and self.stop_cb()):
            return start, end
        open_video, SceneManager, ContentDetector, StatsManager, components = (
            runtime)
        scan_start = max(0.0, float(start) - 1.0)
        scan_end = min(float(timing.duration), float(end) + 1.0)
        if scan_end - scan_start <= 1.0 / max(float(timing.fps), 1e-6):
            return start, end
        try:
            video = open_video(self.source)
            fps = float(video.frame_rate or timing.fps)
            video.seek(scan_start)
            manager = SceneManager(StatsManager())
            manager.auto_downscale = False
            manager.downscale = 2
            manager.add_detector(ContentDetector(
                threshold=27.0,
                min_scene_len=max(1, int(round(2.0 * fps))),
                luma_only=False,
                weights=components(
                    delta_hue=.85, delta_sat=.85, delta_lum=1.0,
                    delta_edges=1.15)))
            manager.detect_scenes(
                video, end_time=video.base_timecode + scan_end,
                show_progress=False)
            cuts = sorted(
                float(cut.get_seconds())
                for cut in manager.get_cut_list(show_warning=False))
            left = max(
                (cut for cut in cuts if cut <= center),
                default=float(start))
            right = min(
                (cut for cut in cuts if cut > center),
                default=float(end))
            bounded_start = max(float(start), left)
            bounded_end = min(float(end), right)
            if bounded_end > bounded_start:
                return bounded_start, bounded_end
        except Exception:
            # Context padding is optional; codec/backend failures must not
            # invalidate an otherwise verified semantic result.
            pass
        return start, end

    def _source_poses(self, pose_model):
        """Load/build a compact pose index aligned with source_times."""
        cache = self._pose_cache_path()
        if cache and cache.is_file():
            try:
                data = np.load(cache, allow_pickle=False)
                values = data["poses"].astype(np.float32)
                if len(values) == len(self.source_times):
                    return [
                        None if np.isnan(item).all() else item
                        for item in values]
            except Exception:
                pass
        poses = []
        for frame_index, (_seconds, frame) in enumerate(_sample_frames(
                self.source, self.sample_interval, self.stop_cb,
                640, 360), 1):
            poses.append(_pose_descriptor(frame, pose_model))
            if self.progress_cb and frame_index % 24 == 0:
                self.progress_cb({
                    "stage": "scene_pose", "current": frame_index,
                    "total": len(self.source_times),
                })
            if self.stop_cb and self.stop_cb():
                return []
        # FFmpeg cadence should match the visual index. Keep alignment strict
        # rather than silently comparing different timestamps.
        if len(poses) != len(self.source_times):
            return poses
        if cache:
            packed = np.stack([
                (pose if pose is not None else
                 np.full((22, 3), np.nan, dtype=np.float32))
                for pose in poses]).astype(np.float32)
            temporary = cache.with_suffix(".tmp.npz")
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(temporary, poses=packed)
                os.replace(temporary, cache)
            except OSError:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
        return poses

    def build_index(self, force=False):
        cache = self._cache_path()
        if cache and cache.is_file() and not force:
            try:
                data = np.load(cache, allow_pickle=False)
                if (int(data["version"]) == INDEX_VERSION and
                        str(data["descriptor_signature"]) ==
                        _descriptor_signature() and
                        abs(float(data["interval"]) - self.sample_interval) < 1e-9):
                    self.source_times = data["times"].astype(np.float64)
                    self.source_descriptors = data["descriptors"].astype(np.float32)
                    if self.progress_cb:
                        self.progress_cb({
                            "stage": "index_cached",
                            "frames": len(self.source_times),
                        })
                    return len(self.source_times)
            except Exception:
                pass

        started = time.monotonic()
        times, descriptors, batch = [], [], []
        worker_count = max(1, min(4, (os.cpu_count() or 2) - 1))

        def describe(item):
            seconds, frame = item
            descriptor_frame = cv2.resize(
                frame, (SAMPLE_WIDTH, SAMPLE_HEIGHT),
                interpolation=cv2.INTER_AREA)
            return seconds, frame_descriptor(descriptor_frame)

        def finish_batch(pool):
            if not batch:
                return
            for seconds, descriptor in pool.map(describe, batch):
                times.append(seconds)
                descriptors.append(descriptor)
            batch.clear()
            if self.progress_cb:
                self.progress_cb({"stage": "index", "frames": len(times),
                                  "elapsed": time.monotonic() - started})

        # A small bounded batch lets OpenCV execute independent descriptors on
        # several cores without retaining decoded video frames indefinitely.
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            for seconds, frame in _sample_frames(
                    self.source, self.sample_interval, self.stop_cb,
                    *self.preview_size):
                if self.preview_cb:
                    self.preview_cb(frame, "source", seconds)
                batch.append((seconds, frame))
                if len(batch) >= 16:
                    finish_batch(pool)
            if not (self.stop_cb and self.stop_cb()):
                finish_batch(pool)
        if self.stop_cb and self.stop_cb():
            self.source_times = np.empty(0, dtype=np.float64)
            self.source_descriptors = np.empty((0, 0), dtype=np.float32)
            return 0
        if not descriptors:
            raise RuntimeError("No video frames were available for indexing")
        if self.progress_cb:
            self.progress_cb({"stage": "index", "frames": len(times),
                              "elapsed": time.monotonic() - started,
                              "complete": True})
        self.source_times = np.asarray(times, dtype=np.float64)
        self.source_descriptors = np.stack(descriptors).astype(np.float32)
        if cache:
            temporary = cache.with_suffix(".tmp.npz")
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    temporary, version=INDEX_VERSION,
                    interval=self.sample_interval,
                    descriptor_signature=_descriptor_signature(),
                    times=self.source_times,
                    descriptors=self.source_descriptors)
                os.replace(temporary, cache)
            except OSError:
                # The computed in-memory index remains fully usable when a
                # read-only profile, antivirus or another process prevents
                # cache persistence. A later run can simply rebuild it.
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
        return len(self.source_times)

    def _ensure_index(self):
        if not len(self.source_times):
            self.build_index()

    def match_descriptor(self, descriptor, limit=5, return_orientation=False):
        self._ensure_index()
        descriptor = np.asarray(descriptor, dtype=np.float32).reshape(
            len(descriptor), -1)
        source = self.source_descriptors.reshape(
            len(self.source_descriptors), self.source_descriptors.shape[1], -1)
        half = max(1, min(source.shape[1], descriptor.shape[0]) // 2)
        normal_views = np.einsum(
            "nvd,wd->nvw", source[:, :half], descriptor[:half])
        mirrored_views = np.einsum(
            "nvd,wd->nvw", source[:, :half], descriptor[half:half * 2])
        normal_cross = np.max(normal_views, axis=(1, 2))
        mirrored_cross = np.max(mirrored_views, axis=(1, 2))
        aligned = np.einsum("nvd,vd->nv", source[:, :3], descriptor[:3])
        protected = (.30 * aligned[:, 0] + .25 * aligned[:, 1] +
                     .45 * aligned[:, 2])
        normal_scores = np.maximum.reduce(
            (normal_cross, aligned[:, 0], protected))
        mirrored_aligned = np.einsum(
            "nvd,vd->nv", source[:, :3], descriptor[half:half + 3])
        mirrored_protected = (
            .30 * mirrored_aligned[:, 0] +
            .25 * mirrored_aligned[:, 1] +
            .45 * mirrored_aligned[:, 2])
        mirrored_scores = np.maximum.reduce((
            mirrored_cross, mirrored_aligned[:, 0], mirrored_protected))
        scores = np.maximum(normal_scores, mirrored_scores)
        orientations = mirrored_scores > normal_scores
        count = max(1, min(int(limit), len(scores)))
        candidates = np.argpartition(scores, -count)[-count:]
        candidates = candidates[np.argsort(scores[candidates])[::-1]]
        if return_orientation:
            return [(float(self.source_times[index]), float(scores[index]),
                     bool(orientations[index])) for index in candidates]
        return [(float(self.source_times[index]), float(scores[index]))
                for index in candidates]

    def find_image(self, image, confidence=0.94):
        """Find an image, stopping refinement when confidence is decisive."""
        if isinstance(image, (str, os.PathLike)):
            frame = _read_image(image)
            if frame is None:
                raise ValueError("The search image could not be read")
        else:
            frame = image
        descriptor = frame_descriptor(frame)
        # Adjacent frames in a quiet shot can exceed .98. Early termination is
        # reserved for a near-identity; transformed images still complete the
        # scan and return the global best candidate.
        decisive_threshold = max(float(confidence), .9975)
        if not len(self.source_times):
            best = None
            for seconds, source_frame in _sample_frames(
                    self.source, None, self.stop_cb,
                    *self.preview_size):
                if self.preview_cb:
                    self.preview_cb(source_frame, "source", seconds)
                # The full-frame view is a cheap first gate. Multi-region DCT
                # is only calculated for plausible candidates, keeping a true
                # all-frame search practical on CPU-only systems.
                gray = cv2.cvtColor(source_frame, cv2.COLOR_BGR2GRAY)
                quick = _structural_descriptor(gray)
                quick_score = float(quick @ descriptor[0])
                if quick_score < min(.78, confidence - .12):
                    score = quick_score
                else:
                    score = descriptor_similarity(
                        frame_descriptor(source_frame), descriptor)
                if best is None or score > best[1]:
                    best = (seconds, score)
                if score >= decisive_threshold:
                    return VisualMatch(0.0, seconds, score), True
            if best is None:
                raise RuntimeError("No video frames were available for searching")
            return VisualMatch(0.0, best[0], best[1]), False
        candidates = self.match_descriptor(descriptor, limit=8)
        timing = probe_video_timing(self.source)
        best_time, best_score = candidates[0]
        # An existing coarse index narrows the expensive all-frame work to a
        # few short windows. Stop as soon as one exact candidate is decisive.
        for candidate_time, coarse_score in candidates:
            start = max(0.0, candidate_time - self.sample_interval)
            window = _window_descriptors(
                self.source, start, self.sample_interval * 2.0,
                min(60.0, timing.fps), self.stop_cb)
            for index, candidate_descriptor in enumerate(window):
                score = descriptor_similarity(candidate_descriptor, descriptor)
                seconds = start + index / min(60.0, timing.fps)
                if score > best_score:
                    best_time, best_score = seconds, score
                if score >= decisive_threshold:
                    frame_time = round(seconds * timing.fps) / timing.fps
                    return VisualMatch(0.0, frame_time, score), True
            if self.stop_cb and self.stop_cb():
                break
            if coarse_score > best_score:
                best_time, best_score = candidate_time, coarse_score
        best_time = round(best_time * timing.fps) / timing.fps
        return VisualMatch(0.0, best_time, best_score), best_score >= confidence

    def find_images(self, images, confidence=.78, decisive=.94,
                    max_results=12):
        """Search several images while sharing the source index/full scan."""
        queries = []
        for image in images:
            frame = _read_image(image)
            if frame is None:
                raise ValueError(f"The search image could not be read: {image}")
            descriptor = frame_descriptor(frame)
            queries.append({
                "path": os.fspath(image), "descriptor": descriptor,
                "quick": descriptor[0], "candidates": [],
            })
        if not queries:
            return []
        self._ensure_index()
        timing = probe_video_timing(self.source)
        comparison_fps = min(60.0, timing.fps)

        for query_index, query in enumerate(queries, 1):
            coarse = self.match_descriptor(query["descriptor"], limit=64)
            centers = []
            for seconds, _score in coarse:
                if all(abs(seconds - existing) >= self.sample_interval * 1.25
                       for existing in centers):
                    centers.append(seconds)
                if len(centers) >= 20:
                    break
            for center in centers:
                start = max(0.0, center - self.sample_interval)
                window = _window_descriptors(
                    self.source, start, self.sample_interval * 2.0,
                    comparison_fps, self.stop_cb)
                for index, candidate_descriptor in enumerate(window):
                    seconds = start + index / comparison_fps
                    score = descriptor_similarity(
                        candidate_descriptor, query["descriptor"])
                    query["candidates"].append((seconds, score))
                if self.stop_cb and self.stop_cb():
                    return []
            if self.progress_cb:
                self.progress_cb({
                    "stage": "image_refine", "current": query_index,
                    "total": len(queries),
                })

        unresolved = [
            query for query in queries
            if not query["candidates"] or
            max(score for _seconds, score in query["candidates"]) < decisive]
        if unresolved:
            frame_count = 0
            gate = min(.78, float(confidence) - .12)
            for seconds, source_frame in _sample_frames(
                    self.source, None, self.stop_cb,
                    *self.preview_size):
                if self.preview_cb:
                    self.preview_cb(source_frame, "source", seconds)
                gray = cv2.cvtColor(source_frame, cv2.COLOR_BGR2GRAY)
                quick = _structural_descriptor(gray)
                plausible = []
                for query in unresolved:
                    quick_score = float(quick @ query["quick"])
                    if quick_score >= gate:
                        plausible.append(query)
                if plausible:
                    descriptor = frame_descriptor(source_frame)
                    for query in plausible:
                        query["candidates"].append((
                            seconds, descriptor_similarity(
                                descriptor, query["descriptor"])))
                frame_count += 1
                if frame_count % 2000 == 0:
                    for query in unresolved:
                        if len(query["candidates"]) > 2000:
                            query["candidates"] = sorted(
                                query["candidates"],
                                key=lambda item: item[1], reverse=True)[:1000]
                if self.progress_cb and frame_count % 120 == 0:
                    self.progress_cb({
                        "stage": "image_scan", "frames": frame_count,
                        "seconds": seconds,
                    })
                if self.stop_cb and self.stop_cb():
                    return []

        result = []
        # Neighboring frames are alternatives for one occurrence, not a row
        # of duplicate timeline results. Distinct matches remain separated.
        minimum_separation = max(1.0 / timing.fps, .75)
        for query in queries:
            by_frame = {}
            for seconds, score in query["candidates"]:
                frame = max(0, min(
                    timing.total_frames - 1, round(seconds * timing.fps)))
                previous = by_frame.get(frame)
                if previous is None or score > previous:
                    by_frame[frame] = float(score)
            ranked = sorted(
                ((frame / timing.fps, score) for frame, score in by_frame.items()),
                key=lambda item: item[1], reverse=True)
            best_score = ranked[0][1] if ranked else 0.0
            floor = max(float(confidence), best_score - .015)
            selected = []
            for seconds, score in ranked:
                if score < floor:
                    break
                if any(abs(seconds - item[0]) < minimum_separation
                       for item in selected):
                    continue
                selected.append((seconds, score))
                if len(selected) >= max(1, int(max_results)):
                    break
            if not selected and ranked:
                selected.append(ranked[0])
            matches = []
            for seconds, score in selected:
                alternatives = [
                    {"seconds": candidate_seconds,
                     "similarity": candidate_score}
                    for candidate_seconds, candidate_score in ranked
                    if (abs(candidate_seconds - seconds) <= .75 and
                        candidate_score >= score - .04)
                ][:15]
                matches.append({
                    "seconds": seconds, "similarity": score,
                    "alternatives": alternatives,
                })
            result.append({
                "query": query["path"], "best_similarity": best_score,
                "matches": matches,
            })
        return result

    def find_similar_scenes(self, references, confidence=.72,
                            maximum_results=80):
        """Find temporal source regions supported by image/video references.

        Each input remains an independent evidence group.  A video contributes
        several observations, while agreement between separate inputs earns a
        small consensus bonus.  This lets additional references strengthen a
        visual concept without requiring every reference to contain identical
        frames.
        """
        self._ensure_index()

        def semantic_frame(frame):
            """Bound semantic input size without changing its geometry."""
            height, width = frame.shape[:2]
            scale = min(320.0 / max(1, width), 320.0 / max(1, height))
            return cv2.resize(
                frame,
                (max(1, round(width * scale)),
                 max(1, round(height * scale))),
                interpolation=(cv2.INTER_AREA if scale < 1.0
                               else cv2.INTER_LINEAR))

        groups = []
        pose_model = None
        # The AI path ends with a stronger multiperson composition encoder.
        # Running the legacy single-person SVD pipeline as well is redundant
        # and becomes combinatorially expensive for reference videos.
        use_legacy_pose = not (
            semantic_model_available() and pose_semantic_model_available())
        mp = (runtime_shared._ensure_mediapipe()
              if use_legacy_pose else None)
        if mp is not None:
            try:
                pose_model = mp.solutions.pose.Pose(
                    static_image_mode=True, model_complexity=1,
                    enable_segmentation=False,
                    min_detection_confidence=.35)
            except Exception:
                pose_model = None
        for reference_index, reference in enumerate(references, 1):
            path = os.fspath(reference)
            image = _read_image(path)
            descriptors = []
            poses = []
            neural_frames = []
            if image is not None:
                # Still references are cheap to normalize in all cardinal
                # orientations. This handles phone metadata, screenshots and
                # deliberately rotated edits without multiplying the source
                # video scan. Duplicate descriptors are harmless evidence
                # within the same reference group, never extra consensus.
                orientations = [
                    image,
                    cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE),
                    cv2.rotate(image, cv2.ROTATE_180),
                    cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE),
                ]
                for orientation_index, oriented in enumerate(orientations):
                    descriptors.append(frame_descriptor(oriented))
                    pose = _pose_descriptor(oriented, pose_model)
                    if pose is not None:
                        poses.append(pose)
                    # CLIP learned natural upright imagery. Cardinal rotations
                    # remain useful to the numerical matcher, but feeding
                    # them as semantic positives dilutes the user's concept
                    # and can promote unrelated compositions.
                    if orientation_index == 0:
                        neural_frames.append(semantic_frame(oriented))
            else:
                if Path(path).suffix.lower() in IMAGE_EXTENSIONS:
                    raise ValueError(
                        "The reference image could not be decoded: " + path)
                reference_timing = probe_video_timing(path)
                semantic_targets = np.linspace(
                    0.0, max(0.0, reference_timing.duration - 1e-3), 48)
                semantic_target_index = 0
                for seconds, frame in _sample_frames(
                        path, 1.0, self.stop_cb,
                        *self.preview_size):
                    if self.preview_cb:
                        self.preview_cb(frame, "target", seconds)
                    descriptors.append(frame_descriptor(frame))
                    pose = _pose_descriptor(frame, pose_model)
                    if pose is not None:
                        poses.append(pose)
                    if (semantic_target_index < len(semantic_targets) and
                            seconds + .5 >=
                            semantic_targets[semantic_target_index]):
                        neural_frames.append(semantic_frame(frame))
                        while (semantic_target_index < len(semantic_targets) and
                               seconds + .5 >=
                               semantic_targets[semantic_target_index]):
                            semantic_target_index += 1
                    if self.stop_cb and self.stop_cb():
                        return []
            if not descriptors:
                raise ValueError(
                    f"No visual frames could be read from reference: {path}")
            # Very long reference videos can contain thousands of nearly
            # duplicate descriptors.  A deterministic cap keeps comparison
            # memory bounded while retaining the complete temporal span.
            if len(descriptors) > 240:
                indexes = np.linspace(
                    0, len(descriptors) - 1, 240).round().astype(int)
                descriptors = [descriptors[index] for index in indexes]
                pose_limit = (24 if image is None and use_legacy_pose else 240)
                if len(poses) > pose_limit:
                    pose_indexes = np.linspace(
                        0, len(poses) - 1, pose_limit).round().astype(int)
                    poses = [poses[index] for index in pose_indexes]
            if len(neural_frames) > 48:
                neural_indexes = np.linspace(
                    0, len(neural_frames) - 1, 48).round().astype(int)
                neural_frames = [
                    neural_frames[index] for index in neural_indexes]
            groups.append({
                "path": path,
                "is_video": image is None,
                "descriptors": np.stack(descriptors).astype(np.float32),
                "poses": poses,
                "neural_frames": neural_frames,
            })
            if self.progress_cb:
                self.progress_cb({
                    "stage": "scene_reference",
                    "current": reference_index,
                    "total": len(references),
                })
        if not groups:
            return []

        source = self.source_descriptors.astype(np.float32)
        group_scores = []
        group_support = []
        for group in groups:
            scores = np.empty(len(source), dtype=np.float32)
            support = np.empty(len(source), dtype=np.int32)
            # Pairwise comparison expands across descriptor views.  Chunking
            # source time keeps the temporary matrix under a fixed ceiling
            # even for hour-long videos and hundreds of reference samples.
            chunk_size = max(16, min(
                128, 24_000 // max(1, len(group["descriptors"]))))
            for start in range(0, len(source), chunk_size):
                end = min(len(source), start + chunk_size)
                pairwise = _pairwise_descriptor_scores(
                    group["descriptors"], source[start:end])
                chunk_scores = np.max(pairwise, axis=0)
                scores[start:end] = chunk_scores
                # Count distinct reference observations that independently
                # support this source moment.
                support[start:end] = np.sum(
                    pairwise >= np.maximum(
                        .68, chunk_scores[None, :] - .035), axis=0)
                if self.stop_cb and self.stop_cb():
                    return []
            group_scores.append(scores)
            group_support.append(support)
        score_matrix = np.stack(group_scores)
        support_matrix = np.stack(group_support)
        ordered = np.sort(score_matrix, axis=0)
        best = ordered[-1]
        agreement = np.sum(score_matrix >= np.maximum(
            .66, best[None, :] - .055), axis=0)
        consensus_bonus = np.minimum(.06, np.maximum(
            0, agreement - 1) * .025)
        scores = np.minimum(1.0, best + consensus_bonus)
        structural_scores = scores.copy()
        semantic_group_scores = None
        semantic_percentile = None
        semantic_reference_support = None
        semantic_support_count = None
        semantic_required_support = 1
        semantic_relation_candidates = None
        pose_groups = [group for group in groups if group["poses"]]
        pose_matrix = None
        pose_consensus = None
        pose_percentile = None
        if len(pose_groups) >= 2 and pose_model is not None:
            source_poses = self._source_poses(pose_model)
            pose_rows = [[
                    max((_pose_similarity(source_pose, reference_pose)
                         for reference_pose in group["poses"]),
                        default=0.0)
                    for group in pose_groups]
                for source_pose in source_poses]
            if self.stop_cb and self.stop_cb():
                try:
                    pose_model.close()
                except Exception:
                    pass
                return []
            pose_matrix = np.asarray(pose_rows, dtype=np.float32).T
            count = min(pose_matrix.shape[1], len(scores))
            if count:
                # The second-strongest reference is the consensus signal.  A
                # single accidental pose cannot override the visual pipeline.
                pose_ordered = np.sort(pose_matrix[:, :count], axis=0)
                top_two_pose = np.mean(pose_ordered[-2:], axis=0)
                self._last_scene_pose_consensus = top_two_pose.copy()

                # Calibrate pose against this video rather than treating a
                # fixed Procrustes distance as universally meaningful.  Body
                # configurations common in the source receive little weight;
                # only its rarest 2.5 percent can become a strong semantic
                # match.  A three-sample maximum represents a short temporal
                # neighbourhood: compression, motion blur, or one occluded
                # frame must not split an otherwise coherent moment.
                temporal_pose = top_two_pose.copy()
                if count > 1:
                    temporal_pose[1:] = np.maximum(
                        temporal_pose[1:], top_two_pose[:-1])
                    temporal_pose[:-1] = np.maximum(
                        temporal_pose[:-1], top_two_pose[1:])
                valid_pose = top_two_pose[top_two_pose > 0.0]
                pose_percentile = np.zeros(count, dtype=np.float32)
                if len(valid_pose) >= 16:
                    ordered_pose = np.sort(valid_pose)
                    pose_percentile = (
                        np.searchsorted(
                            ordered_pose, temporal_pose, side="right") /
                        float(len(ordered_pose))).astype(np.float32)
                pose_score = np.clip(
                    (pose_percentile - .975) / .025, 0.0, 1.0)
                pose_score = .72 + .26 * pose_score
                pose_score[pose_percentile < .975] = 0.0
                structural_consensus = (
                    .65 * best[:count] +
                    .35 * np.mean(ordered[-2:, :count], axis=0))
                semantic_score = (
                    .25 * structural_consensus + .75 * pose_score)
                # Multiple usable human references express a shared semantic
                # request.  In that case pose consensus is the gate, while
                # structure distinguishes similarly posed occurrences.  The
                # original structural pipeline remains the fallback when pose
                # evidence is absent or MediaPipe is unavailable.
                scores[:count] = semantic_score
                pose_consensus = top_two_pose
        if pose_model is not None:
            try:
                pose_model.close()
            except Exception:
                pass

        # General semantic retrieval is a separate evidence path.  It scans
        # the source once, persists compact embeddings, and learns the query
        # relative to this video's own background distribution.  A candidate
        # must be both an extreme semantic neighbor and a robust outlier; high
        # rank alone is insufficient because every unrelated query has a
        # mathematical nearest neighbor.
        if semantic_model_available() and not (
                self.stop_cb and self.stop_cb()):
            try:
                pre_semantic_scores = scores.copy()
                with SemanticEncoder(self.acceleration) as encoder:
                    source_semantic = self._source_semantic_embeddings(encoder)
                    if len(source_semantic) == len(scores):
                        semantic_rows = []
                        semantic_centroids = []
                        for group in groups:
                            reference_vectors = encoder.encode(
                                group["neural_frames"], stop_cb=self.stop_cb)
                            if not len(reference_vectors):
                                continue
                            semantic_rows.append(np.max(
                                reference_vectors @ source_semantic.T,
                                axis=0))
                            centroid = np.mean(reference_vectors, axis=0)
                            centroid /= max(
                                float(np.linalg.norm(centroid)), 1e-9)
                            semantic_centroids.append(centroid)
                        if semantic_rows:
                            semantic_group_scores = np.stack(
                                semantic_rows).astype(np.float32)
                            ordered_semantic = np.sort(
                                semantic_group_scores, axis=0)
                            consensus_count = min(
                                2, len(ordered_semantic))
                            semantic_consensus = np.mean(
                                ordered_semantic[-consensus_count:], axis=0)
                            query_centroid = np.mean(
                                semantic_centroids, axis=0)
                            query_centroid /= max(
                                float(np.linalg.norm(query_centroid)), 1e-9)
                            centroid_score = source_semantic @ query_centroid
                            semantic_raw = (
                                .55 * semantic_consensus +
                                .45 * centroid_score)

                            # Diagonal shrinkage whitens common content in the
                            # source.  Repeated backgrounds/people become the
                            # unlabeled negative distribution, while features
                            # shared by the references retain discriminative
                            # weight.  This is a bounded positive-unlabeled
                            # classifier requiring no training iterations.
                            source_mean = np.mean(source_semantic, axis=0)
                            source_variance = np.var(
                                source_semantic, axis=0)
                            variance_floor = max(
                                float(np.mean(source_variance)), 1e-6)
                            scale = np.sqrt(
                                .75 * source_variance +
                                .25 * variance_floor)
                            whitened_source = (
                                source_semantic - source_mean) / scale
                            whitened_source /= np.maximum(
                                np.linalg.norm(
                                    whitened_source, axis=1, keepdims=True),
                                1e-9)
                            whitened_query = (
                                query_centroid - source_mean) / scale
                            whitened_query /= max(
                                float(np.linalg.norm(whitened_query)), 1e-9)
                            contrast = whitened_source @ whitened_query
                            raw_rank = _percentile_ranks(semantic_raw)
                            contrast_rank = _percentile_ranks(contrast)
                            semantic_percentile = (
                                .85 * raw_rank + .15 * contrast_rank)
                            median = float(np.median(semantic_raw))
                            mad = float(np.median(np.abs(
                                semantic_raw - median)))
                            robust_sigma = max(1.4826 * mad, 1e-4)
                            robust_z = (
                                semantic_raw - median) / robust_sigma
                            # Raw semantic rarity carries the main decision.
                            # Contrast against this particular source is a
                            # veto against ubiquitous backgrounds, not a
                            # second equally weighted classifier: some valid
                            # concepts legitimately repeat throughout a film.
                            (semantic_reference_support,
                             semantic_support_count,
                             semantic_required_support) = (
                                _semantic_reference_consensus(
                                    semantic_group_scores))
                            reference_consensus = (
                                semantic_support_count >=
                                semantic_required_support)
                            if (any(group["is_video"] for group in groups) or
                                    len(groups) >= 3):
                                broad = np.flatnonzero(
                                    (raw_rank >= .90) &
                                    (semantic_support_count >= max(
                                        1, semantic_required_support - 1)))
                                if len(broad):
                                    ranked_broad = broad[np.argsort(
                                        semantic_raw[broad])[::-1]]
                                    semantic_relation_candidates = (
                                        ranked_broad[:128])
                            rare = ((raw_rank >= .980) &
                                    (contrast_rank >= .850) &
                                    (robust_z >= 1.25) &
                                    reference_consensus)
                            semantic_confidence = np.zeros_like(
                                semantic_raw, dtype=np.float32)
                            semantic_confidence[rare] = (
                                .72 + .26 * np.clip(
                                    (raw_rank[rare] - .980) /
                                    .020, 0.0, 1.0))
                            # One weak/occluded second must not punch a hole in
                            # a coherent result, but dilation remains bounded
                            # to the immediate temporal neighborhood.
                            temporal_semantic = semantic_confidence.copy()
                            if len(temporal_semantic) > 1:
                                temporal_semantic[1:] = np.maximum(
                                    temporal_semantic[1:],
                                    semantic_confidence[:-1])
                                temporal_semantic[:-1] = np.maximum(
                                    temporal_semantic[:-1],
                                    semantic_confidence[1:])
                            structural_confidence = np.clip(
                                (structural_scores - .50) / .40,
                                0.0, 1.0)
                            prior_confidence = np.clip(
                                (pre_semantic_scores - .50) / .40,
                                0.0, 1.0)
                            corroboration = np.maximum(
                                structural_confidence, prior_confidence)
                            semantic_path = (
                                .80 * temporal_semantic +
                                .20 * corroboration)
                            # Once the semantic model is available it becomes
                            # the gate.  Geometry/pose may corroborate a
                            # concept but cannot emit unrelated results alone.
                            # This deliberate abstention policy is the key
                            # protection against plausible-looking false hits.
                            scores = semantic_path
                            self._last_scene_semantic_percentile = (
                                semantic_percentile.copy())
                            if self.progress_cb:
                                self.progress_cb({
                                    "stage": "scene_semantic",
                                    "current": len(source_semantic),
                                    "total": len(source_semantic),
                                })
            except Exception as exc:
                # The AI pack is an optional precision layer.  The numerical
                # structural/pose pipeline remains fully functional without
                # it or when a third-party runtime cannot be loaded.
                semantic_group_scores = None
                semantic_percentile = None
                semantic_reference_support = None
                semantic_support_count = None
                if self.progress_cb:
                    self.progress_cb({
                        "stage": "scene_semantic_fallback",
                        "error": str(exc),
                    })
        best_overall = float(np.max(scores))
        if best_overall < float(confidence):
            return []
        threshold = max(float(confidence), min(.86, best_overall - .11))

        active = np.flatnonzero(scores >= threshold)
        if not len(active):
            return []
        timing = probe_video_timing(self.source)
        groups_found = []
        current = [int(active[0])]
        max_gap = max(1.25, self.sample_interval * 2.25)
        for index in active[1:]:
            index = int(index)
            if (self.source_times[index] -
                    self.source_times[current[-1]] <= max_gap):
                current.append(index)
            else:
                groups_found.append(current)
                current = [index]
        groups_found.append(current)
        relation_temporal_context = False

        # Global semantic embeddings deliberately understand broad concepts.
        # Their remaining finalists are reranked by a tiny pose-trained visual
        # backbone which is substantially more sensitive to multiperson
        # arrangement.  It runs only on candidate peaks and references, never
        # over the full source, so modest computers retain bounded cost.
        if (len(groups) > 1 and groups_found and
                semantic_percentile is not None and
                pose_semantic_model_available()):
            try:
                broad_relation = (
                    semantic_relation_candidates is not None and
                    (any(group["is_video"] for group in groups) or
                     len(groups) >= 3))
                if broad_relation:
                    candidate_peaks = sorted(
                        int(index) for index in semantic_relation_candidates)
                else:
                    candidate_peaks = [
                        indexes[int(np.argmax(scores[indexes]))]
                        for indexes in groups_found]
                capture = cv2.VideoCapture(self.source)
                candidate_frames = []
                candidate_results = []
                try:
                    for result_index, peak_index in enumerate(candidate_peaks):
                        capture.set(
                            cv2.CAP_PROP_POS_MSEC,
                            float(self.source_times[peak_index]) * 1000.0)
                        ok, frame = capture.read()
                        if ok and frame is not None:
                            candidate_frames.append(frame)
                            candidate_results.append(result_index)
                finally:
                    capture.release()
                if candidate_frames:
                    with PoseSemanticEncoder(self.acceleration) as encoder:
                        reference_vectors = []
                        for group in groups:
                            vectors = encoder.encode(
                                group["neural_frames"], self.stop_cb)
                            reference_vectors.append(vectors)
                        candidate_vectors = encoder.encode(
                            candidate_frames, self.stop_cb)
                    if len(candidate_vectors) == len(candidate_frames):
                        relation_rows = []
                        for vectors in reference_vectors:
                            if len(vectors):
                                relation_rows.append(np.max(
                                    vectors @ candidate_vectors.T, axis=0))
                        if relation_rows:
                            relation_matrix = np.stack(relation_rows)
                            required = min(
                                len(relation_matrix),
                                max(2, int(np.ceil(
                                    len(relation_matrix) * .60))))
                            relation_scores = np.mean(
                                np.sort(relation_matrix, axis=0)[-required:],
                                axis=0)
                            best_relation = float(np.max(relation_scores))
                            spread = best_relation - float(
                                np.min(relation_scores))
                            # Filter only when this independent model has a
                            # meaningful margin. Near-ties contain no honest
                            # evidence and must not be resolved arbitrarily.
                            if spread >= .025:
                                # Precision is more valuable than recall in a
                                # search result: candidates outside a narrow,
                                # independently measured composition margin
                                # are omitted instead of presented as guesses.
                                gate = best_relation - .015
                                if broad_relation:
                                    accepted_indexes = []
                                    for relation_index, value in enumerate(
                                            relation_scores):
                                        if float(value) < gate:
                                            continue
                                        source_index = candidate_peaks[
                                            relation_index]
                                        relation_confidence = (
                                            .72 + .26 * np.clip(
                                                (float(value) - gate) /
                                                max(best_relation - gate,
                                                    1e-6), 0.0, 1.0))
                                        scores[source_index] = max(
                                            float(scores[source_index]),
                                            float(relation_confidence))
                                        accepted_indexes.append(source_index)
                                    accepted_indexes.sort()
                                    relation_clusters = []
                                    for index in accepted_indexes:
                                        if (relation_clusters and
                                                self.source_times[index] -
                                                self.source_times[
                                                    relation_clusters[-1][-1]] <=
                                                max(18.0,
                                                    self.sample_interval * 18)):
                                            relation_clusters[-1].append(index)
                                        else:
                                            relation_clusters.append([index])
                                    # A reference video describes an activity
                                    # through repeated observations. Isolated
                                    # nearest neighbors are therefore weaker
                                    # evidence than a temporally persistent
                                    # concentration. Keep dense occurrences;
                                    # if none exists, abstain to the single
                                    # strongest candidate instead of emitting
                                    # a timeline full of guesses.
                                    dense_clusters = [
                                        cluster for cluster in relation_clusters
                                        if len(cluster) >= 3
                                    ]
                                    if dense_clusters:
                                        strongest_count = max(
                                            len(cluster)
                                            for cluster in dense_clusters)
                                        filtered = [
                                            cluster for cluster in dense_clusters
                                            if len(cluster) == strongest_count
                                        ]
                                    else:
                                        filtered = []
                                    if not filtered and len(relation_scores):
                                        strongest = candidate_peaks[int(
                                            np.argmax(relation_scores))]
                                        filtered = [[strongest]]
                                else:
                                    accepted_results = {
                                        candidate_results[index]
                                        for index, value in enumerate(
                                            relation_scores)
                                        if float(value) >= gate
                                    }
                                    filtered = [
                                        indexes for result_index, indexes in
                                        enumerate(groups_found)
                                        if result_index in accepted_results
                                    ]
                                if filtered:
                                    groups_found = filtered
                                    relation_temporal_context = broad_relation
                            self._last_scene_relation_scores = (
                                relation_scores.copy())
                            if self.progress_cb:
                                self.progress_cb({
                                    "stage": "scene_relation",
                                    "current": len(candidate_frames),
                                    "total": len(candidate_frames),
                                })
            except Exception as exc:
                if self.progress_cb:
                    self.progress_cb({
                        "stage": "scene_relation_fallback",
                        "error": str(exc),
                    })

        results = []
        reference_bank = np.concatenate([
            group["descriptors"] for group in groups], axis=0)
        if len(reference_bank) > 240:
            bank_indexes = np.linspace(
                0, len(reference_bank) - 1, 240).round().astype(int)
            reference_bank = reference_bank[bank_indexes]
        refinement_fps = min(12.0, timing.fps)
        for indexes in groups_found:
            local_scores = scores[indexes]
            peak_index = indexes[int(np.argmax(local_scores))]
            pose_led = bool(
                pose_percentile is not None and
                peak_index < len(pose_percentile) and
                pose_percentile[peak_index] >= .975)
            # When semantic inference succeeded, every surviving score came
            # through its gate (including one-sample temporal persistence).
            semantic_led = semantic_percentile is not None
            start = max(0.0, float(self.source_times[indexes[0]]) -
                        self.sample_interval * .5)
            end = min(timing.duration,
                      float(self.source_times[indexes[-1]]) +
                      self.sample_interval * .5)
            if end - start < max(.35, self.sample_interval * .5):
                center = float(self.source_times[peak_index])
                start = max(0.0, center - self.sample_interval * .5)
                end = min(timing.duration, center + self.sample_interval * .5)
            if relation_temporal_context:
                # Sparse semantic confirmations identify the occurrence, not
                # necessarily its first/last meaningful frame. Add bounded,
                # duration-aware handles so exports contain the surrounding
                # action without reopening the acceptance gate to unrelated
                # candidates.
                context = min(10.0, max(5.0, (end - start) * .15))
                start = max(0.0, start - context)
                end = min(timing.duration, end + context)
                start, end = self._scene_context_bounds(
                    float(self.source_times[peak_index]), start, end, timing)
            # Refine only a bounded neighborhood.  This gives frame-near
            # boundaries without paying native-frame analysis over the whole
            # source.  A lower hysteresis threshold keeps the complete shot
            # around the strongest matching moment.
            window_start = max(0.0, start - self.sample_interval * 1.5)
            window_end = min(
                timing.duration, end + self.sample_interval * 1.5)
            refined = _window_descriptors(
                self.source, window_start,
                max(1.0 / refinement_fps, window_end - window_start),
                refinement_fps, self.stop_cb)
            if len(refined) and not pose_led and not semantic_led:
                refined_scores = np.empty(len(refined), dtype=np.float32)
                for chunk_start in range(0, len(refined), 32):
                    chunk_end = min(len(refined), chunk_start + 32)
                    pairwise = _pairwise_descriptor_scores(
                        reference_bank, refined[chunk_start:chunk_end])
                    refined_scores[chunk_start:chunk_end] = np.max(
                        pairwise, axis=0)
                expected_peak = int(round(
                    (float(self.source_times[peak_index]) - window_start) *
                    refinement_fps))
                expected_peak = max(
                    0, min(len(refined) - 1, expected_peak))
                search_radius = max(1, int(round(
                    self.sample_interval * 1.5 * refinement_fps)))
                low = max(0, expected_peak - search_radius)
                high = min(len(refined), expected_peak + search_radius + 1)
                refined_peak = low + int(np.argmax(
                    refined_scores[low:high]))
                edge_threshold = max(.64, threshold - .08)
                left = right = refined_peak
                misses = 0
                while left > 0:
                    if refined_scores[left - 1] >= edge_threshold:
                        misses = 0
                    else:
                        misses += 1
                        if misses > 1:
                            break
                    left -= 1
                misses = 0
                while right + 1 < len(refined):
                    if refined_scores[right + 1] >= edge_threshold:
                        misses = 0
                    else:
                        misses += 1
                        if misses > 1:
                            break
                    right += 1
                start = max(0.0, window_start + left / refinement_fps)
                end = min(timing.duration,
                          window_start + (right + 1) / refinement_fps)
                peak_index_score = float(refined_scores[refined_peak])
            else:
                peak_index_score = float(scores[peak_index])
            contributing = [
                groups[group_index]["path"]
                for group_index in range(len(groups))
                if score_matrix[group_index, peak_index] >= max(
                    .66, best[peak_index] - .055)
            ]
            evidence = int(np.sum(support_matrix[:, peak_index]))
            if pose_led and pose_matrix is not None:
                pose_evidence_index = max(
                    indexes,
                    key=lambda index: (
                        float(pose_consensus[index])
                        if (pose_consensus is not None and
                            index < len(pose_consensus)) else 0.0))
                pose_at_peak = pose_matrix[:, pose_evidence_index]
                pose_limit = max(
                    .04, float(np.max(pose_at_peak)) - .06)
                pose_contributing = [
                    group["path"]
                    for group, similarity in zip(
                        pose_groups, pose_at_peak)
                    if similarity >= pose_limit
                ]
                contributing = list(dict.fromkeys(
                    contributing + pose_contributing))
                evidence = max(
                    evidence,
                    int(np.count_nonzero(pose_at_peak >= pose_limit)))
            if semantic_led and semantic_group_scores is not None:
                semantic_evidence_index = peak_index
                if semantic_support_count is not None:
                    semantic_evidence_index = max(
                        indexes,
                        key=lambda index: (
                            int(semantic_support_count[index]),
                            float(np.mean(
                                semantic_group_scores[:, index]))))
                semantic_at_peak = semantic_group_scores[
                    :, semantic_evidence_index]
                if semantic_reference_support is not None:
                    supported = semantic_reference_support[
                        :, semantic_evidence_index]
                else:
                    semantic_limit = max(
                        .10, float(np.max(semantic_at_peak)) - .06)
                    supported = semantic_at_peak >= semantic_limit
                semantic_contributing = [
                    group["path"] for group, accepted in zip(groups, supported)
                    if accepted
                ]
                contributing = list(dict.fromkeys(
                    contributing + semantic_contributing))
                evidence = max(
                    evidence, int(np.count_nonzero(supported)))
            if (not contributing and semantic_group_scores is not None and
                    len(groups) == 1):
                semantic_at_peak = semantic_group_scores[:, peak_index]
                strongest = int(np.argmax(semantic_at_peak))
                contributing = [groups[strongest]["path"]]
                evidence = max(1, evidence)
            results.append({
                "start_seconds": start,
                "end_seconds": max(start + 1.0 / timing.fps, end),
                "peak_seconds": float(self.source_times[peak_index]),
                "confidence": max(
                    float(scores[peak_index]), peak_index_score),
                "reference_files": contributing,
                "evidence_count": max(1, evidence),
            })
        results.sort(key=lambda item: (
            -item["confidence"], item["start_seconds"]))
        results = results[:max(1, int(maximum_results))]
        results.sort(key=lambda item: item["start_seconds"])
        if self.progress_cb:
            self.progress_cb({
                "stage": "scene_match", "current": len(results),
                "total": len(self.source_times), "complete": True,
            })
        return results

    @staticmethod
    def _temporal_alignment(reference_times, candidate_rows,
                            continuity_weight=0.12):
        """Choose candidates using both appearance and edit continuity."""
        if not candidate_rows:
            return []
        paths = []
        scores = np.asarray([candidate[1] for candidate in candidate_rows[0]],
                            dtype=np.float64)
        paths.append(np.full(len(scores), -1, dtype=np.int32))
        for row_index in range(1, len(candidate_rows)):
            previous = candidate_rows[row_index - 1]
            current = candidate_rows[row_index]
            reference_delta = max(
                0.001, reference_times[row_index] - reference_times[row_index - 1])
            next_scores = np.empty(len(current), dtype=np.float64)
            parents = np.empty(len(current), dtype=np.int32)
            for current_index, candidate in enumerate(current):
                current_time, appearance = candidate[:2]
                transitions = []
                for previous_index, previous_candidate in enumerate(previous):
                    previous_time = previous_candidate[0]
                    delta_error = abs((current_time - previous_time) - reference_delta)
                    continuity = np.exp(-delta_error / max(reference_delta, 0.25))
                    transitions.append(scores[previous_index] +
                                       continuity_weight * continuity)
                parent = int(np.argmax(transitions))
                parents[current_index] = parent
                next_scores[current_index] = float(appearance) + transitions[parent]
            paths.append(parents)
            scores = next_scores
        selected = [int(np.argmax(scores))]
        for row_index in range(len(candidate_rows) - 1, 0, -1):
            selected.append(int(paths[row_index][selected[-1]]))
        selected.reverse()
        return [candidate_rows[row][candidate] for row, candidate in enumerate(selected)]

    def coarse_video_matches(self, reference, interval_seconds=1.0,
                             candidate_limit=8):
        """Match sampled reference frames against the indexed source."""
        self._ensure_index()
        reference_times, candidate_rows = [], []
        for seconds, frame in _sample_frames(
                reference, interval_seconds, self.stop_cb,
                *self.preview_size):
            if self.preview_cb:
                self.preview_cb(frame, "target", seconds)
            reference_times.append(seconds)
            descriptor_frame = cv2.resize(
                frame, (SAMPLE_WIDTH, SAMPLE_HEIGHT),
                interpolation=cv2.INTER_AREA)
            candidate_rows.append(self.match_descriptor(
                frame_descriptor(descriptor_frame), limit=candidate_limit,
                return_orientation=True))
            if self.progress_cb:
                self.progress_cb({"stage": "match", "frames": len(reference_times),
                                  "reference_seconds": seconds})
        aligned = self._temporal_alignment(reference_times, candidate_rows)
        return [VisualMatch(reference_time, source_time, score, mirrored)
                for reference_time, (source_time, score, mirrored)
                in zip(reference_times, aligned)]

    def refine_boundary(self, reference, reference_center, source_center,
                        entering=True, radius_seconds=1.25,
                        minimum_similarity=.78):
        """Refine one coarse cut using only a short, bounded frame window."""
        reference_timing = probe_video_timing(reference)
        source_timing = probe_video_timing(self.source)
        comparison_fps = min(30.0, max(
            reference_timing.fps, source_timing.fps))
        radius = max(.25, float(radius_seconds))
        reference_start = max(0.0, float(reference_center) - radius)
        source_start = max(0.0, float(source_center) - radius)
        duration = radius * 2.0
        reference_descriptors = _window_descriptors(
            reference, reference_start, duration, comparison_fps, self.stop_cb)
        source_descriptors = _window_descriptors(
            self.source, source_start, duration, comparison_fps, self.stop_cb)
        pairwise = _pairwise_descriptor_scores(
            reference_descriptors, source_descriptors)
        if not pairwise.size:
            return float(reference_center), float(source_center), 0.0

        expected_shift = round(
            ((float(source_center) - source_start) -
             (float(reference_center) - reference_start)) * comparison_fps)
        shift_radius = max(2, int(round(comparison_fps * .75)))
        best = None
        for shift in range(expected_shift - shift_radius,
                           expected_shift + shift_radius + 1):
            reference_indices = np.arange(len(reference_descriptors))
            source_indices = reference_indices + shift
            valid = ((source_indices >= 0) &
                     (source_indices < len(source_descriptors)))
            diagonal = pairwise[reference_indices[valid], source_indices[valid]]
            if len(diagonal) < 3:
                continue
            # Boundary windows intentionally contain unmatched frames on one
            # side. The upper quartile identifies the correct alignment while
            # the confirmation pass below finds the actual transition.
            quality = float(np.percentile(diagonal, 75))
            distance_penalty = abs(shift - expected_shift) * 0.0005
            candidate = (quality - distance_penalty, shift, valid, diagonal)
            if best is None or candidate[0] > best[0]:
                best = candidate
        if best is None:
            return float(reference_center), float(source_center), 0.0
        quality, shift, valid, diagonal = best
        valid_reference = np.flatnonzero(valid)
        boundary_in_diagonal = _confirmed_boundary_index(
            diagonal, entering, minimum_similarity,
            confirmation_frames=max(2, round(comparison_fps * .08)))
        if boundary_in_diagonal is None:
            return float(reference_center), float(source_center), quality
        boundary_in_diagonal = min(
            boundary_in_diagonal, len(valid_reference) - 1)
        reference_index = int(valid_reference[boundary_in_diagonal])
        source_index = reference_index + shift
        reference_seconds = reference_start + reference_index / comparison_fps
        source_seconds = source_start + source_index / comparison_fps
        # Return actual media frame boundaries, not the temporary comparison
        # cadence used by the low-resolution refinement windows.
        reference_seconds = (
            round(reference_seconds * reference_timing.fps) /
            reference_timing.fps)
        source_seconds = round(source_seconds * source_timing.fps) / source_timing.fps
        return (
            reference_seconds,
            source_seconds,
            quality,
        )

    def refine_segments(self, reference, coarse_segments,
                        radius_seconds=1.25, minimum_similarity=.78):
        """Refine only matched segment edges and keep a gap-complete timeline."""
        coarse = list(coarse_segments)
        if not coarse:
            return []
        timing = probe_video_timing(reference)
        source_timing = probe_video_timing(self.source)
        refined = []
        def refinement_safe(item):
            if not item.matched:
                return False
            reference_span = max(
                1e-9, item.reference_end - item.reference_start)
            source_span = max(0.0, item.source_end - item.source_start)
            speed = source_span / reference_span
            # Boundary refinement follows a frame-by-frame diagonal.  Outside
            # this range the coarse dense samples are more truthful than a
            # forced 1x refinement of an accelerated or frozen edit.
            return .72 <= speed <= 1.40

        total_edges = sum(2 for item in coarse if refinement_safe(item))
        completed_edges = 0
        for item in coarse:
            if self.stop_cb and self.stop_cb():
                return []
            if not item.matched:
                refined.append(item)
                continue
            if not refinement_safe(item):
                refined.append(item)
                continue
            start_reference, start_source, start_quality = self.refine_boundary(
                reference, item.reference_start, item.source_start,
                entering=True, radius_seconds=radius_seconds,
                minimum_similarity=minimum_similarity)
            completed_edges += 1
            if self.progress_cb:
                self.progress_cb({
                    "stage": "refine", "edges": completed_edges,
                    "total_edges": total_edges,
                })
            end_reference, end_source, end_quality = self.refine_boundary(
                reference, item.reference_end, item.source_end,
                entering=False, radius_seconds=radius_seconds,
                minimum_similarity=minimum_similarity)
            completed_edges += 1
            if self.progress_cb:
                self.progress_cb({
                    "stage": "refine", "edges": completed_edges,
                    "total_edges": total_edges,
                })
            if end_reference <= start_reference or end_source <= start_source:
                refined.append(item)
                continue
            refined.append(ReconstructionSegment(
                start_reference, end_reference, start_source, end_source,
                min(1.0, max(item.confidence,
                             (start_quality + end_quality) / 2.0)), True,
                item.mirrored))

        # Every pair shares one reference boundary. Resolve tiny discrepancies
        # once so the final edit has neither overlaps nor missing duration.
        boundaries = [0.0]
        for left, right in zip(refined, refined[1:]):
            if left.matched and not right.matched:
                boundary = left.reference_end
            elif right.matched and not left.matched:
                boundary = right.reference_start
            elif left.matched and right.matched:
                boundary = (left.reference_end + right.reference_start) / 2.0
            else:
                boundary = (left.reference_end + right.reference_start) / 2.0
            boundaries.append(max(boundaries[-1], min(timing.duration, boundary)))
        boundaries.append(timing.duration)

        complete = []
        for index, item in enumerate(refined):
            start, end = boundaries[index], boundaries[index + 1]
            if end <= start:
                continue
            source_start = item.source_start
            source_end = item.source_end
            if item.matched:
                # Preserve the refined source cadence when a shared boundary
                # moved by a fraction of a frame during reconciliation.
                reference_span = max(
                    1e-9, item.reference_end - item.reference_start)
                speed = max(
                    0.0, (item.source_end - item.source_start) /
                    reference_span)
                source_start += (start - item.reference_start) * speed
                source_end += (end - item.reference_end) * speed
                source_start = round(
                    source_start * source_timing.fps) / source_timing.fps
                source_end = round(
                    source_end * source_timing.fps) / source_timing.fps
            complete.append(ReconstructionSegment(
                start, end, source_start, source_end,
                item.confidence, item.matched, item.mirrored))
        return complete

    @staticmethod
    def matches_to_segments(matches, interval_seconds=1.0,
                            minimum_similarity=0.78,
                            isolated_similarity=0.96):
        """Convert coarse matches into found ranges and black-fill gaps."""
        if not matches:
            return []
        interval = max(0.05, float(interval_seconds))
        segments = []
        current = [matches[0]]

        def compatible(group, match):
            previous = group[-1]
            if previous.similarity < minimum_similarity or match.similarity < minimum_similarity:
                return (previous.similarity < minimum_similarity and
                        match.similarity < minimum_similarity)
            reference_delta = match.reference_seconds - previous.reference_seconds
            source_delta = match.source_seconds - previous.source_seconds
            if previous.mirrored != match.mirrored or reference_delta <= 0:
                return False
            speed = source_delta / reference_delta
            if not (-.15 <= speed <= 12.0):
                return False
            previous_speeds = []
            for left, right in zip(group, group[1:]):
                delta_reference = right.reference_seconds - left.reference_seconds
                if delta_reference > 0:
                    previous_speeds.append(
                        (right.source_seconds - left.source_seconds) /
                        delta_reference)
            if not previous_speeds:
                return True
            typical = float(np.median(previous_speeds[-4:]))
            tolerance = max(.65, abs(typical) * .55)
            return abs(speed - typical) <= tolerance

        def finish(group):
            found = (
                all(item.similarity >= minimum_similarity for item in group) and
                (len(group) > 1 or
                 group[0].similarity >= isolated_similarity))
            confidence = float(np.median([item.similarity for item in group]))
            source_end = None
            if found:
                source_steps = [
                    right.source_seconds - left.source_seconds
                    for left, right in zip(group, group[1:])
                    if right.source_seconds >= left.source_seconds]
                tail_step = (float(np.median(source_steps[-4:]))
                             if source_steps else interval)
                source_end = group[-1].source_seconds + max(.001, tail_step)
            return ReconstructionSegment(
                reference_start=group[0].reference_seconds,
                reference_end=group[-1].reference_seconds + interval,
                source_start=group[0].source_seconds if found else None,
                source_end=source_end,
                confidence=confidence,
                matched=found,
                mirrored=bool(group[0].mirrored) if found else False)

        for match in matches[1:]:
            if compatible(current, match):
                current.append(match)
            else:
                segments.append(finish(current))
                current = [match]
        segments.append(finish(current))
        return segments

    @staticmethod
    def source_frames_for_output(source_start_frame, source_fps,
                                 output_frame_count, output_fps):
        """Map an output timeline to real source frames without interpolation.

        Repeated indices are intentional when a 23.976 fps source must occupy
        a 30 fps reference timeline. No synthetic in-between image is created.
        Fraction arithmetic prevents drift across long reconstructed edits.
        """
        source_rate = Fraction(str(source_fps))
        output_rate = Fraction(str(output_fps))
        if source_rate <= 0 or output_rate <= 0:
            raise ValueError("Frame rates must be positive")
        start = int(source_start_frame)
        count = max(0, int(output_frame_count))
        ratio = source_rate / output_rate
        return [start + int(index * ratio + Fraction(1, 2))
                for index in range(count)]

    @staticmethod
    def restoration_encoder_attempts(accelerator):
        """Return quality options with a guaranteed software fallback."""
        requested = str(accelerator or "cpu").lower()
        hardware = {
            "nvidia": ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "19",
                       "-rc", "vbr", "-b:v", "0", "-spatial_aq", "1",
                       "-temporal_aq", "1", "-rc-lookahead", "20"],
            "amd": ["-c:v", "h264_amf", "-quality", "balanced",
                    "-rc", "vbr_peak"],
            "intel": ["-c:v", "h264_qsv", "-preset", "medium",
                      "-global_quality", "20"],
            "apple": ["-c:v", "h264_videotoolbox", "-q:v", "65"],
        }.get(requested)
        # x264 otherwise scales its worker pool to every logical core.  The
        # reconstruction filter graph already has independent work to do, so
        # keeping the encoder pool bounded preserves UI/system responsiveness.
        software = ["-c:v", "libx264", "-crf", "16", "-preset", "medium",
                    "-tune", "film", "-threads", "4"]
        return [hardware, software] if hardware else [software]

    @staticmethod
    def ensure_render_space(reference, output):
        """Fail before expensive work when the destination cannot hold a render."""
        destination = Path(output).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            reference_bytes = Path(reference).stat().st_size
        except OSError:
            reference_bytes = 0
        # CRF output varies considerably with motion/noise. Reserve twice the
        # target size (at least 512 MiB) plus 1 GiB for muxing, filesystem and
        # application headroom instead of discovering a full disk at 82%.
        estimated_output = max(512 * 1024 ** 2, reference_bytes * 2)
        required = estimated_output + 1024 ** 3
        available = shutil.disk_usage(destination.parent).free
        if available < required:
            raise RuntimeError(
                "Insufficient disk space for Restoration. "
                f"The destination has {available / 1024 ** 3:.2f} GB free; "
                f"at least {required / 1024 ** 3:.2f} GB is required. "
                f"Free space or move the Scenespy cache/output from "
                f"{destination.parent}.")
        return required, available

    @staticmethod
    def precision_pass_supported(matches, audio_matches=()):
        """Require broad audio or visual evidence before dense indexing."""
        if any(
                float(item.get("similarity") or 0) >= .82 and
                float(item.get("coverage") or 0) >= .80
                for item in (audio_matches or ())):
            return True
        similarities = np.asarray(
            [item.similarity for item in (matches or ())], dtype=np.float32)
        if len(similarities) < 8:
            return False
        strong = int(np.count_nonzero(similarities >= .88))
        return bool(
            strong >= max(4, int(np.ceil(len(similarities) * .20))) and
            float(np.quantile(similarities, .75)) >= .88)

    def export_reconstruction(self, reference, segments, output,
                              accelerator="cpu"):
        """Render a gap-complete reconstruction using no frame interpolation."""
        items = list(segments)
        if not items:
            raise ValueError("At least one reconstruction segment is required")
        reference_timing = probe_video_timing(reference)
        if reference_timing.width <= 0 or reference_timing.height <= 0:
            raise RuntimeError("The reference video resolution is unavailable")
        destination = Path(output).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.ensure_render_space(reference, destination)
        temporary = destination.with_name(
            f".{destination.stem}.{hashlib.sha256(os.urandom(16)).hexdigest()[:12]}.part"
            f"{destination.suffix or '.mp4'}")
        filter_script = temporary.with_suffix(temporary.suffix + ".filters.txt")
        width, height = reference_timing.width, reference_timing.height
        fps = reference_timing.fps
        filters, labels = [], []
        total_output_frames = max(
            1, int(reference_timing.total_frames or
                   round(reference_timing.duration * fps)))
        previous_end_frame = 0
        for item_index, item in enumerate(items):
            start_frame = previous_end_frame
            end_frame = (total_output_frames if item_index == len(items) - 1
                         else max(start_frame, min(
                             total_output_frames,
                             round(item.reference_end * fps))))
            previous_end_frame = end_frame
            frame_count = end_frame - start_frame
            if frame_count <= 0:
                continue
            duration = frame_count / fps
            label = f"v{len(labels)}"
            labels.append(f"[{label}]")
            if item.matched:
                source_duration = max(
                    1e-9, float(item.source_end) - float(item.source_start))
                time_scale = duration / source_duration
                orientation_filter = "hflip," if item.mirrored else ""
                filters.append(
                    f"[0:v]trim=start={item.source_start:.9f}:end={item.source_end:.9f},"
                    f"setpts={time_scale:.12f}*(PTS-STARTPTS),"
                    f"{orientation_filter}"
                    f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,"
                    f"fps={fps:.12f},"
                    f"tpad=stop_mode=clone:stop_duration={duration + 1 / fps:.9f},"
                    f"trim=end_frame={frame_count},setpts=PTS-STARTPTS[{label}]"
                )
            else:
                filters.append(
                    f"color=c=black:s={width}x{height}:r={fps:.12f}:"
                    f"d={duration + 1 / fps:.9f},trim=end_frame={frame_count},"
                    f"setpts=PTS-STARTPTS[{label}]"
                )
        if not labels:
            raise RuntimeError("The reconstruction has no output video frames")
        filters.append(
            "".join(labels) +
            f"concat=n={len(labels)}:v=1:a=0,"
            f"trim=end_frame={total_output_frames},"
            "setpts=PTS-STARTPTS[vout]")
        filter_script.write_text(";".join(filters), encoding="utf-8")
        command_base = [
            ffmpeg_path(), "-y", "-v", "error",
            # A graph with hundreds of trim/scale branches can otherwise
            # create a thread pool per branch (observed at >1,400 threads).
            # Two graph workers retain useful parallelism while bounding RAM
            # and preventing the desktop from becoming unresponsive.
            "-filter_complex_threads", "2", "-i", self.source,
            "-i", str(reference), "-filter_complex_script", str(filter_script),
            "-map", "[vout]",
        ]
        if reference_timing.has_audio:
            # The edit is authoritative: preserve every one of its audio
            # tracks, their order and metadata, including over black gaps.
            command_base += [
                "-map", "1:a?", "-c:a", "copy", "-map_metadata", "1"]

        def run_export(codec_options):
            command = [
                *command_base, *codec_options, "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                "-progress", "pipe:1", "-nostats", str(temporary),
            ]
            creationflags = CREATE_NO_WINDOW
            if os.name == "nt":
                creationflags |= 0x00004000  # BELOW_NORMAL_PRIORITY_CLASS
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, env=external_process_env(),
                creationflags=creationflags)
            register_child_process(process)
            output_lines = []
            try:
                while True:
                    if self.stop_cb and self.stop_cb():
                        process.terminate()
                        try:
                            process.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                        return None, []
                    raw = process.stdout.readline()
                    if not raw:
                        if process.poll() is not None:
                            break
                        time.sleep(.01)
                        continue
                    line = raw.decode(errors="replace").strip()
                    if line.startswith(("out_time_ms=", "out_time_us=")):
                        try:
                            seconds = int(line.split("=", 1)[1]) / 1_000_000
                        except (ValueError, IndexError):
                            continue
                        if self.progress_cb:
                            self.progress_cb({
                                "stage": "render", "seconds": seconds,
                                "duration": reference_timing.duration,
                            })
                    elif line and not line.startswith((
                            "frame=", "fps=", "stream_", "bitrate=",
                            "total_size=", "out_time=", "dup_frames=",
                            "drop_frames=", "speed=", "progress=")):
                        output_lines.append(line)
                        output_lines = output_lines[-80:]
                return process.wait(), output_lines
            finally:
                unregister_child_process(process)
                try:
                    process.stdout.close()
                except Exception:
                    pass

        try:
            failures = []
            attempts = self.restoration_encoder_attempts(accelerator)
            for attempt_index, codec_options in enumerate(attempts):
                temporary.unlink(missing_ok=True)
                return_code, output_lines = run_export(codec_options)
                if return_code is None:
                    return None
                if return_code == 0 and temporary.is_file() and temporary.stat().st_size:
                    break
                failures.append("\n".join(output_lines).strip())
                if attempt_index + 1 < len(attempts) and self.progress_cb:
                    self.progress_cb({
                        "stage": "render_fallback", "accelerator": "cpu",
                        "reason": failures[-1],
                    })
            else:
                raise RuntimeError(
                    next((message for message in reversed(failures) if message),
                         "FFmpeg could not export the restoration"))
            if self.progress_cb:
                self.progress_cb({
                    "stage": "render", "seconds": reference_timing.duration,
                    "duration": reference_timing.duration,
                    "complete": True,
                })
            os.replace(temporary, destination)
            return str(destination)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                filter_script.unlink(missing_ok=True)
            except OSError:
                pass

    def export_comparison_proxy(self, reference, output):
        """Create a small, silent proxy while preserving media timestamps."""
        destination = Path(output).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.stem}.{hashlib.sha256(os.urandom(16)).hexdigest()[:12]}.part.mp4")
        command = [
            ffmpeg_path(), "-y", "-v", "error", "-i", str(reference),
            "-map", "0:v:0", "-map", "0:a?", "-sn", "-dn",
            "-vf", ("scale=640:360:force_original_aspect_ratio=decrease:"
                    "force_divisible_by=2"),
            "-fps_mode", "passthrough", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "24", "-g", "24",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            str(temporary),
        ]
        try:
            result = run_hidden_cancelable(
                command, stop_cb=self.stop_cb, capture_output=True,
                low_priority=True)
            if result.returncode:
                if self.stop_cb and self.stop_cb():
                    return None
                message = (result.stderr or b"").decode(
                    errors="replace").strip()
                raise RuntimeError(
                    message or "FFmpeg could not create the comparison proxy")
            os.replace(temporary, destination)
            return str(destination)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    @staticmethod
    def write_probe_report(path, matches):
        payload = {"matches": [asdict(match) for match in matches]}
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

