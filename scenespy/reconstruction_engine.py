"""Visual search and edit reconstruction primitives.

The engine is deliberately independent from Qt.  It builds a reusable,
low-resolution visual index and uses temporal continuity to distinguish real
matches from visually similar isolated frames.
"""

from __future__ import annotations

import hashlib
import json
import os
import base64
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import shared as runtime_shared
from .semantic_engine import (DinoVisualEncoder, SEMANTIC_MODEL_VERSION,
                              PoseSemanticEncoder, SemanticEncoder,
                              dino_model_available,
                              pose_semantic_model_available,
                              semantic_model_available)
from .shared import (CREATE_NO_WINDOW, external_process_env, ffmpeg_path,
                     ffprobe_path,
                     register_child_process, run_hidden_cancelable,
                     unregister_child_process)


INDEX_VERSION = 11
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
    video_start: float = 0.0
    audio_start: float = 0.0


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


def _normalized_path_key(path):
    """Stable comparison key for persisted reference paths."""
    try:
        return os.path.normcase(os.path.abspath(os.path.normpath(
            os.fspath(path))))
    except (TypeError, ValueError):
        return ""


def _rasterize_reference_mask(mask_data, width, height):
    """Replay normalized editor strokes into an 8-bit inclusion mask."""
    width, height = max(1, int(width)), max(1, int(height))
    result = np.zeros((height, width), dtype=np.uint8)
    if not isinstance(mask_data, dict):
        return result
    short_side = max(1, min(width, height))
    for stroke in mask_data.get("strokes") or []:
        if not isinstance(stroke, dict):
            continue
        encoded_region = stroke.get("region_png")
        if encoded_region:
            try:
                raw = base64.b64decode(str(encoded_region), validate=True)
                region = cv2.imdecode(
                    np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if region is not None and region.size:
                    region = cv2.resize(
                        region, (width, height), interpolation=cv2.INTER_NEAREST)
                    if stroke.get("mode") == "erase":
                        result[region >= 128] = 0
                    else:
                        result[region >= 128] = 255
            except (ValueError, TypeError):
                pass
            continue
        points = []
        for value in stroke.get("points") or []:
            if not isinstance(value, (list, tuple)) or len(value) < 2:
                continue
            try:
                x = int(round(np.clip(float(value[0]), 0.0, 1.0) *
                              (width - 1)))
                y = int(round(np.clip(float(value[1]), 0.0, 1.0) *
                              (height - 1)))
            except (TypeError, ValueError):
                continue
            points.append((x, y))
        if not points:
            continue
        try:
            radius = float(stroke.get("radius") or .035)
        except (TypeError, ValueError):
            radius = .035
        thickness = max(2, int(round(
            np.clip(radius, .002, .25) * short_side * 2.0)))
        color = 0 if stroke.get("mode") == "erase" else 255
        cv2.circle(result, points[0], max(1, thickness // 2), color, -1,
                   lineType=cv2.LINE_AA)
        for first, second in zip(points, points[1:]):
            cv2.line(result, first, second, color, thickness,
                     lineType=cv2.LINE_AA)
    return result


def _masked_reference_view(frame, mask_data, padding_ratio=.18,
                           background_strength=.38):
    """Return a context-preserving crop that emphasizes the painted area."""
    if frame is None or not getattr(frame, "size", 0):
        return None
    height, width = frame.shape[:2]
    mask = _rasterize_reference_mask(mask_data, width, height)
    ys, xs = np.nonzero(mask >= 32)
    if not len(xs):
        return None
    padding = max(6, int(round(max(
        int(xs.max()) - int(xs.min()) + 1,
        int(ys.max()) - int(ys.min()) + 1) * max(
            .02, min(.75, float(padding_ratio))))))
    x0 = max(0, int(xs.min()) - padding)
    x1 = min(width, int(xs.max()) + padding + 1)
    y0 = max(0, int(ys.min()) - padding)
    y1 = min(height, int(ys.max()) + padding + 1)
    crop = frame[y0:y1, x0:x1].copy()
    crop_mask = mask[y0:y1, x0:x1]
    if not crop.size:
        return None
    background = cv2.GaussianBlur(crop, (0, 0), sigmaX=7.0, sigmaY=7.0)
    background = np.clip(background.astype(np.float32) * max(
        .10, min(.80, float(background_strength))),
                         0, 255).astype(np.uint8)
    alpha = cv2.GaussianBlur(crop_mask, (0, 0), sigmaX=1.25)
    alpha = (alpha.astype(np.float32) / 255.0)[..., None]
    return np.clip(crop.astype(np.float32) * alpha +
                   background.astype(np.float32) * (1.0 - alpha),
                   0, 255).astype(np.uint8)


def _masked_reference_views(frame, mask_data):
    """Build tight, balanced and contextual views of one painted object."""
    views = []
    for padding, background in ((.07, .24), (.18, .38), (.40, .52)):
        view = _masked_reference_view(
            frame, mask_data, padding_ratio=padding,
            background_strength=background)
        if view is not None:
            views.append(view)
    return views


def _video_frame_at(path, seconds):
    """Decode one reference-video frame for a persisted mask."""
    capture = cv2.VideoCapture(os.fspath(path))
    try:
        if not capture.isOpened():
            return None
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(seconds)) * 1000.0)
        ok, frame = capture.read()
        return frame if ok and frame is not None else None
    finally:
        capture.release()


def probe_video_timing(path):
    command = [
        ffprobe_path(),
        "-v", "error",
        "-show_entries", (
            "stream=codec_type,avg_frame_rate,r_frame_rate,nb_frames,width,height,duration,start_time:"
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
    try:
        video_start = float(stream.get("start_time") or 0.0)
    except (TypeError, ValueError):
        video_start = 0.0
    audio_starts = []
    for item in streams:
        if item.get("codec_type") != "audio":
            continue
        try:
            audio_starts.append(float(item.get("start_time") or 0.0))
        except (TypeError, ValueError):
            pass
    audio_start = min(audio_starts) if audio_starts else video_start
    return VideoTiming(
        fps, duration, max(1, total_frames),
        int(stream.get("width") or 0), int(stream.get("height") or 0),
        audio_track_count > 0, audio_track_count,
        video_start, audio_start)


def _probe_video_packet_count(path):
    """Count encoded video packets without decoding the rendered file."""
    command = [
        ffprobe_path(), "-v", "error", "-select_streams", "v:0",
        "-count_packets", "-show_entries", "stream=nb_read_packets",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ]
    completed = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL, env=external_process_env(),
        creationflags=CREATE_NO_WINDOW, check=False)
    if completed.returncode:
        return 0
    try:
        return max(0, int(completed.stdout.decode().strip()))
    except (TypeError, ValueError):
        return 0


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


def _active_picture_gray(gray):
    """Remove only contiguous, near-black padding around the active picture.

    Exported square/vertical edits are commonly stored inside a wider frame.
    Keeping those synthetic bars in the descriptor can make logos and other
    high-contrast frames look more similar than the actual source crop.
    """
    height, width = gray.shape[:2]
    if height < 16 or width < 16:
        return gray
    values = gray.astype(np.float32)
    active_columns = ((values.mean(axis=0) > 6.0) |
                      (values.std(axis=0) > 5.0))
    active_rows = ((values.mean(axis=1) > 6.0) |
                   (values.std(axis=1) > 5.0))
    columns = np.flatnonzero(active_columns)
    rows = np.flatnonzero(active_rows)
    if not len(columns) or not len(rows):
        return gray
    detected_left, detected_right = int(columns[0]), int(columns[-1]) + 1
    detected_top, detected_bottom = int(rows[0]), int(rows[-1]) + 1
    left_margin, right_margin = detected_left, width - detected_right
    top_margin, bottom_margin = detected_top, height - detected_bottom

    def padded_pair(first, second, size):
        minimum = size * .12
        return (first >= minimum and second >= minimum and
                max(first, second) <= min(first, second) * 2.5)

    # A dark scene can legitimately have empty space on one edge. Synthetic
    # aspect-ratio padding instead forms a substantial, roughly balanced pair.
    if padded_pair(left_margin, right_margin, width):
        left, right = detected_left, detected_right
    else:
        left, right = 0, width
    if padded_pair(top_margin, bottom_margin, height):
        top, bottom = detected_top, detected_bottom
    else:
        top, bottom = 0, height
    # Never turn a genuinely dark or sparsely lit frame into a tiny crop.
    if ((left == 0 and right == width and top == 0 and bottom == height) or
            (right - left) < width * .35 or
            (bottom - top) < height * .35):
        return gray
    return gray[top:bottom, left:right]


def frame_descriptor(frame):
    """Return a compact, overlay-resistant structural descriptor.

    Color is intentionally discarded. Multiple views prevent a subtitle,
    corner watermark or letterbox from dominating the comparison while the
    full view still helps when the edit itself is cropped or zoomed.
    """
    if frame is None or not getattr(frame, "size", 0):
        raise ValueError("A non-empty image is required")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    gray = _active_picture_gray(gray)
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
    # Aspect-compatible windows are essential when a square or vertical edit
    # is a tight crop of a wide source. Keep a fixed view count for every
    # frame so cached indexes and vectorized matching remain homogeneous.
    square_side = min(height, width)
    if width >= height:
        extent = width - square_side
        for ratio in (0.0, .25, .5, .75, 1.0):
            left = round(extent * ratio)
            views.append(gray[:, left:left + square_side])
    else:
        extent = height - square_side
        for ratio in (0.0, .25, .5, .75, 1.0):
            top = round(extent * ratio)
            views.append(gray[top:top + square_side, :])
    tight_side = max(8, round(square_side * .62))
    for y_ratio in (0.0, .5, 1.0):
        top = round((height - tight_side) * y_ratio)
        for x_ratio in (0.0, .5, 1.0):
            left = round((width - tight_side) * x_ratio)
            views.append(gray[top:top + tight_side,
                              left:left + tight_side])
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


def _dino_pairwise_scores(reference, source, chunk_size=32):
    """Compare DINO global meaning and translation-tolerant local parts."""
    reference = np.asarray(reference, dtype=np.float32)
    source = np.asarray(source, dtype=np.float32)
    if (reference.ndim != 3 or source.ndim != 3 or
            not len(reference) or not len(source)):
        return np.empty((len(reference), len(source)), dtype=np.float32)
    result = np.empty((len(reference), len(source)), dtype=np.float32)
    local_reference = reference[:, 1:]
    for start in range(0, len(source), max(1, int(chunk_size))):
        end = min(len(source), start + max(1, int(chunk_size)))
        chunk = source[start:end]
        global_score = reference[:, 0] @ chunk[:, 0].T
        local = np.einsum(
            "rvd,csd->rcvs", local_reference, chunk[:, 1:],
            optimize=True)
        # A few strongly corresponding parts are more robust to occlusion
        # than averaging every background region. Mutual coverage prevents a
        # single generic patch from manufacturing a high match.
        forward = np.max(local, axis=3)
        reverse = np.max(local, axis=2)
        forward_count = min(3, forward.shape[2])
        reverse_count = min(3, reverse.shape[2])
        forward_top = np.partition(
            forward, -forward_count, axis=2)[:, :, -forward_count:].mean(2)
        reverse_top = np.partition(
            reverse, -reverse_count, axis=2)[:, :, -reverse_count:].mean(2)
        result[:, start:end] = (
            .30 * global_score + .35 * forward_top + .35 * reverse_top)
    return result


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
    error_stream = tempfile.TemporaryFile()
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=error_stream,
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
        try:
            return_code = process.wait(timeout=(3 if stop_cb and stop_cb()
                                                else None))
        except subprocess.TimeoutExpired:
            process.kill()
            return_code = process.wait()
        if return_code and not (stop_cb and stop_cb()):
            error_stream.seek(0)
            error = error_stream.read().decode(errors="replace").strip()
            raise RuntimeError(error or "FFmpeg could not sample the video")
    finally:
        unregister_child_process(process)
        for stream in (process.stdout, error_stream):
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
    error_stream = tempfile.TemporaryFile()
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=error_stream,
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
        try:
            return_code = process.wait(timeout=(3 if stop_cb and stop_cb()
                                                else None))
        except subprocess.TimeoutExpired:
            process.kill()
            return_code = process.wait()
        if return_code and not (stop_cb and stop_cb()):
            error_stream.seek(0)
            error = error_stream.read().decode(errors="replace").strip()
            raise RuntimeError(error or "FFmpeg could not decode a refinement window")
    finally:
        unregister_child_process(process)
        for stream in (process.stdout, error_stream):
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


def _sustained_similarity_bounds(values, core_start, core_end, threshold,
                                 confirmation=3):
    """Expand a core until similarity stays below ``threshold``."""
    values = np.asarray(values, dtype=np.float32)
    if not len(values):
        return 0, 0
    core_start = max(0, min(int(core_start), len(values) - 1))
    core_end = max(core_start, min(int(core_end), len(values) - 1))
    confirmation = max(1, int(confirmation))

    right = len(values) - 1
    low_start = None
    low_count = 0
    for index in range(core_end + 1, len(values)):
        if float(values[index]) < float(threshold):
            if low_start is None:
                low_start = index
            low_count += 1
            if low_count >= confirmation:
                right = max(core_end, low_start - 1)
                break
        else:
            low_start = None
            low_count = 0

    left = 0
    low_end = None
    low_count = 0
    for index in range(core_start - 1, -1, -1):
        if float(values[index]) < float(threshold):
            if low_end is None:
                low_end = index
            low_count += 1
            if low_count >= confirmation:
                left = min(core_start, low_end + 1)
                break
        else:
            low_end = None
            low_count = 0
    if low_count and low_count < confirmation:
        # The file boundary is itself confirmation that a low-confidence
        # prefix cannot belong to the core; do not absorb title/black frames
        # merely because fewer than ``confirmation`` samples precede it.
        left = min(core_start, low_count)
    return left, right


def _strong_score_valley(values, minimum_gap=.025):
    """Return a natural low/high split only when a real score valley exists."""
    ordered = np.sort(np.asarray(values, dtype=np.float32))
    if len(ordered) < 8:
        return None
    gaps = np.diff(ordered)
    # Avoid treating one extreme high value as a population. A small low
    # outlier group (black/title frames) is valid and intentionally retained.
    low = max(1, int(np.floor(len(ordered) * .03)))
    high = min(len(gaps), int(np.ceil(len(ordered) * .80)))
    if high <= low:
        return None
    local = gaps[low:high]
    position = low + int(np.argmax(local))
    gap = float(gaps[position])
    if gap < float(minimum_gap):
        return None
    return float((ordered[position] + ordered[position + 1]) * .5)


def _informative_reference_frame(frame):
    """Reject empty/title frames which are dangerous max-pool positives."""
    if frame is None or not getattr(frame, "size", 0):
        return False
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean = float(np.mean(gray))
    deviation = float(np.std(gray))
    return 8.0 < mean < 247.0 and deviation >= 10.0


class ReconstructionEngine:
    def __init__(self, source, sample_interval=1.0, cache_dir=None,
                 stop_cb=None, progress_cb=None, preview_cb=None,
                 preview_size=None, acceleration="cpu",
                 enable_ai_assist=True):
        self.source = str(Path(source).resolve())
        self.sample_interval = max(0.1, float(sample_interval))
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else None
        self.stop_cb = stop_cb
        self.progress_cb = progress_cb
        self.preview_cb = preview_cb
        self.preview_size = tuple(preview_size or (SAMPLE_WIDTH, SAMPLE_HEIGHT))
        self.acceleration = str(acceleration or "cpu")
        self.enable_ai_assist = bool(enable_ai_assist)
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
        for seconds, frame in _sample_frames(
                self.source, self.sample_interval, self.stop_cb, 320, 180):
            if self.preview_cb:
                self.preview_cb(frame, "source", seconds)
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
                # Search results often come from fast edits.  Two seconds
                # can hide several real shots and let context padding cross
                # into unrelated action.  Half a second still rejects flash
                # noise while retaining normal short-form cuts.
                min_scene_len=max(1, int(round(.5 * fps))),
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

    def _scene_cut_times(self, timing):
        """Detect full-source visual cuts with the Scene Detection profile."""
        runtime = runtime_shared._ensure_scenedetect()
        if runtime is None or (self.stop_cb and self.stop_cb()):
            return []
        open_video, SceneManager, ContentDetector, StatsManager, components = (
            runtime)
        try:
            video = open_video(self.source)
            fps = float(video.frame_rate or timing.fps)
            manager = SceneManager(StatsManager())
            manager.auto_downscale = False
            manager.downscale = 2
            manager.add_detector(ContentDetector(
                threshold=27.0,
                min_scene_len=max(1, int(round(.5 * fps))),
                luma_only=False,
                weights=components(
                    delta_hue=.85, delta_sat=.85, delta_lum=1.0,
                    delta_edges=1.15)))
            manager.detect_scenes(video, show_progress=False)
            return sorted(float(cut.get_seconds()) for cut in
                          manager.get_cut_list(show_warning=False))
        except Exception:
            return []

    @staticmethod
    def _clamp_to_detected_shot(center, start, end, cut_times, duration):
        """Clamp a result to the single detected shot containing its peak."""
        center = max(0.0, min(float(duration), float(center)))
        start = max(0.0, min(center, float(start)))
        end = min(float(duration), max(center, float(end)))
        if not cut_times:
            return start, end
        left = max((cut for cut in cut_times if cut <= center), default=0.0)
        right = min((cut for cut in cut_times if cut > center),
                    default=float(duration))
        bounded_start = max(start, float(left))
        bounded_end = min(end, float(right))
        return ((bounded_start, bounded_end)
                if bounded_end > bounded_start else (start, end))

    def _same_export_context(self, previous, current, semantic_source,
                             cut_times):
        """Decide whether neighboring hits belong to one exportable scene.

        A camera cut is only a shot boundary.  We bridge a short unmatched
        shot when both hits express the same references and the video's own
        semantic distribution says their surroundings remain coherent.
        """
        gap = float(current["start_seconds"] - previous["end_seconds"])
        if gap <= 1.0 / 120.0:
            return True
        previous_duration = max(
            0.0, float(previous["end_seconds"] -
                       previous["start_seconds"]))
        current_duration = max(
            0.0, float(current["end_seconds"] -
                       current["start_seconds"]))
        maximum_gap = min(8.0, max(
            1.5, .30 * (previous_duration + current_duration)))
        if gap > maximum_gap:
            return False
        previous_refs = set(previous.get("reference_files") or [])
        current_refs = set(current.get("reference_files") or [])
        if previous_refs and current_refs and not (
                previous_refs & current_refs):
            return False
        crossed_cuts = sum(
            previous["end_seconds"] < cut < current["start_seconds"]
            for cut in (cut_times or []))
        if crossed_cuts > 2:
            return False
        if not len(self.source_times):
            return False
        previous_index = int(np.argmin(np.abs(
            self.source_times - float(previous["peak_seconds"]))))
        current_index = int(np.argmin(np.abs(
            self.source_times - float(current["peak_seconds"]))))
        if (semantic_source is not None and
                len(semantic_source) == len(self.source_times)):
            first = semantic_source[previous_index].astype(np.float32)
            second = semantic_source[current_index].astype(np.float32)
            first /= max(float(np.linalg.norm(first)), 1e-9)
            second /= max(float(np.linalg.norm(second)), 1e-9)
            peak_similarity = float(first @ second)
            source_to_first = semantic_source @ first
            peak_floor = max(.72, float(np.percentile(
                source_to_first, 82.0)))
            if peak_similarity < peak_floor:
                return False
            bridge = np.flatnonzero(
                (self.source_times >= previous["end_seconds"]) &
                (self.source_times <= current["start_seconds"]))
            if not len(bridge):
                return True
            centroid = first + second
            centroid /= max(float(np.linalg.norm(centroid)), 1e-9)
            all_context = semantic_source @ centroid
            bridge_values = all_context[bridge]
            # The intervening shot need not match the searched object, but it
            # must remain more contextually related than an ordinary moment
            # from elsewhere in this particular source.
            bridge_floor = max(.64, float(np.percentile(
                all_context, 58.0)))
            return bool(float(np.median(bridge_values)) >= bridge_floor)
        # AI-pack-free fallback is deliberately conservative: only one very
        # short cut with strongly related structural appearance may merge.
        if gap > 1.5 or crossed_cuts > 1:
            return False
        structural = _pairwise_descriptor_scores(
            self.source_descriptors[previous_index:previous_index + 1],
            self.source_descriptors[current_index:current_index + 1])
        return bool(structural.size and float(structural[0, 0]) >= .84)

    def _refine_local_semantic_context(
            self, clusters, candidate_indexes, candidate_vectors,
            semantic_source, timing):
        """Refine sparse matches using the appearance of their local core."""
        if (not clusters or semantic_source is None or
                len(semantic_source) != len(self.source_times) or
                not len(candidate_vectors)):
            return clusters
        vector_by_index = {
            int(index): vector
            for index, vector in zip(candidate_indexes, candidate_vectors)
        }
        windows = []
        needed = set()
        for cluster in clusters:
            core_start, core_end = int(cluster[0]), int(cluster[-1])
            duration = max(
                self.sample_interval,
                float(self.source_times[core_end] -
                      self.source_times[core_start]))
            extension = min(60.0, max(30.0, duration * .75))
            low_time = max(0.0, float(self.source_times[core_start]) - extension)
            high_time = min(
                float(timing.duration),
                float(self.source_times[core_end]) + extension)
            window = np.flatnonzero(
                (self.source_times >= low_time) &
                (self.source_times <= high_time))
            windows.append(window)
            needed.update(int(index) for index in window)
        if not needed:
            return clusters

        decoded_indexes = []
        decoded_frames = []
        capture = cv2.VideoCapture(self.source)
        try:
            for index in sorted(needed):
                if self.stop_cb and self.stop_cb():
                    return clusters
                capture.set(
                    cv2.CAP_PROP_POS_MSEC,
                    float(self.source_times[index]) * 1000.0)
                ok, frame = capture.read()
                if ok and frame is not None:
                    decoded_indexes.append(index)
                    decoded_frames.append(frame)
        finally:
            capture.release()
        if not decoded_frames:
            return clusters
        with PoseSemanticEncoder(self.acceleration) as encoder:
            decoded_vectors = encoder.encode(decoded_frames, self.stop_cb)
        if len(decoded_vectors) != len(decoded_indexes):
            return clusters
        decoded_by_index = {
            index: vector
            for index, vector in zip(decoded_indexes, decoded_vectors)
        }

        refined = []
        for cluster, window in zip(clusters, windows):
            available = np.asarray([
                int(index) for index in window
                if int(index) in decoded_by_index], dtype=np.int32)
            core_vectors = [
                vector_by_index[int(index)] for index in cluster
                if int(index) in vector_by_index]
            if len(available) < 3 or not core_vectors:
                refined.append(cluster)
                continue
            pose_centroid = np.mean(core_vectors, axis=0)
            pose_centroid /= max(float(np.linalg.norm(pose_centroid)), 1e-9)
            core_low, core_high = int(cluster[0]), int(cluster[-1])
            semantic_core = semantic_source[core_low:core_high + 1]
            semantic_centroid = np.mean(semantic_core, axis=0)
            semantic_centroid /= max(
                float(np.linalg.norm(semantic_centroid)), 1e-9)
            pose_values = np.stack([
                decoded_by_index[int(index)] for index in available
            ]) @ pose_centroid
            semantic_values = semantic_source[available] @ semantic_centroid
            local_values = .72 * pose_values + .28 * semantic_values
            core_mask = ((available >= core_low) & (available <= core_high))
            core_values = local_values[core_mask]
            if len(core_values) < 3:
                refined.append(cluster)
                continue
            median = float(np.median(core_values))
            mad = float(np.median(np.abs(core_values - median)))
            threshold = float(np.percentile(core_values, 25)) - max(
                .010, 2.0 * 1.4826 * mad)
            core_positions = np.flatnonzero(core_mask)
            left, right = _sustained_similarity_bounds(
                local_values, int(core_positions[0]), int(core_positions[-1]),
                threshold, confirmation=3)
            refined.append([
                int(index) for index in available[left:right + 1]])
        return refined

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

    def _rerank_image_candidates(self, queries, timing):
        """Apply bounded DINO evidence to non-decisive image candidates."""
        if (not self.enable_ai_assist or not dino_model_available() or
                not queries or (self.stop_cb and self.stop_cb())):
            return
        eligible = []
        for query in queries:
            if not query["candidates"]:
                continue
            best = max(score for _seconds, score in query["candidates"])
            # Exact numerical matches need no learned interpretation, while
            # very weak rows contain no responsible shortlist to rerank.
            if .55 <= best < .9975:
                eligible.append(query)
        if not eligible:
            return

        try:
            with DinoVisualEncoder(self.acceleration) as encoder:
                total = len(eligible)
                for query_index, query in enumerate(eligible, 1):
                    if self.stop_cb and self.stop_cb():
                        return
                    by_frame = {}
                    for seconds, score in query["candidates"]:
                        frame_number = max(0, min(
                            timing.total_frames - 1,
                            round(float(seconds) * timing.fps)))
                        previous = by_frame.get(frame_number)
                        if previous is None or score > previous[1]:
                            by_frame[frame_number] = (
                                frame_number / timing.fps, float(score))
                    shortlist = sorted(
                        by_frame.values(), key=lambda item: item[1],
                        reverse=True)[:24]
                    query_frame = _read_image(query["path"])
                    source_frames = self._frames_at_times(
                        self.source, [item[0] for item in shortlist],
                        self.stop_cb)
                    available = [
                        item for item in shortlist
                        if float(item[0]) in source_frames]
                    if (query_frame is None or len(available) < 2):
                        continue
                    query_frame = cv2.resize(
                        query_frame, (448, 252), interpolation=cv2.INTER_AREA)
                    encoded = encoder.encode_views(
                        [query_frame] + [source_frames[float(item[0])]
                                         for item in available],
                        stop_cb=self.stop_cb)
                    if len(encoded) != len(available) + 1:
                        return
                    learned = _dino_pairwise_scores(
                        encoded[:1], encoded[1:])[0]
                    median = float(np.median(learned))
                    fused_by_frame = {}
                    for item, learned_score in zip(available, learned):
                        frame_number = round(item[0] * timing.fps)
                        fused_by_frame[frame_number] = (
                            self._restoration_ai_fusion(
                                item[1], learned_score, median))
                    adjusted = []
                    for seconds, score in query["candidates"]:
                        frame_number = round(float(seconds) * timing.fps)
                        adjusted.append((
                            seconds,
                            fused_by_frame.get(frame_number, float(score))))
                    query["candidates"] = adjusted
                    if self.progress_cb:
                        self.progress_cb({
                            "stage": "image_ai", "current": query_index,
                            "total": total,
                        })
        except Exception:
            # Find Image remains fully functional without the AI pack or when
            # a model/runtime/device fails during this optional refinement.
            return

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

        self._rerank_image_candidates(queries, timing)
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
                            maximum_results=80, masks=None):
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

        masks_by_source = {}
        for mask in masks or []:
            if not isinstance(mask, dict) or not (mask.get("strokes") or []):
                continue
            key = _normalized_path_key(mask.get("source"))
            if key:
                masks_by_source.setdefault(key, []).append(mask)
        has_reference_masks = bool(masks_by_source)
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
            dino_frames = []
            masked_neural_frames = []
            masked_dino_frames = []
            reference_masks = masks_by_source.get(_normalized_path_key(path), [])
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
                        normalized = semantic_frame(oriented)
                        neural_frames.append(normalized)
                        # DINO's visual matching may safely treat these as
                        # alternative views inside one reference group. They
                        # improve inverted/mirrored object retrieval without
                        # telling TinyCLIP that orientation has no meaning.
                        dino_frames.extend((
                            normalized,
                            cv2.flip(normalized, 1),
                            cv2.flip(normalized, 0),
                            cv2.flip(normalized, -1),
                        ))
                for mask in reference_masks:
                    for focused in _masked_reference_views(image, mask):
                        normalized = semantic_frame(focused)
                        masked_neural_frames.append(normalized)
                        masked_dino_frames.extend((
                            normalized, cv2.flip(normalized, 1),
                            cv2.flip(normalized, 0), cv2.flip(normalized, -1)))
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
                        if _informative_reference_frame(frame):
                            normalized = semantic_frame(frame)
                            neural_frames.append(normalized)
                            dino_frames.append(normalized)
                        while (semantic_target_index < len(semantic_targets) and
                               seconds + .5 >=
                               semantic_targets[semantic_target_index]):
                            semantic_target_index += 1
                    if self.stop_cb and self.stop_cb():
                        return []
                for mask in reference_masks:
                    mask_frame = _video_frame_at(
                        path, mask.get("seconds") or 0.0)
                    for focused in _masked_reference_views(mask_frame, mask):
                        normalized = semantic_frame(focused)
                        masked_neural_frames.append(normalized)
                        masked_dino_frames.extend((
                            normalized, cv2.flip(normalized, 1),
                            cv2.flip(normalized, 0), cv2.flip(normalized, -1)))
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
            if len(masked_neural_frames) > 32:
                indexes = np.linspace(
                    0, len(masked_neural_frames) - 1, 32).round().astype(int)
                masked_neural_frames = [
                    masked_neural_frames[index] for index in indexes]
            # A mask is an explicit focus instruction.  Its softly contextual
            # view replaces the full-frame semantic evidence for this group;
            # otherwise the model's max aggregation could still accept a
            # background match and silently ignore what the user painted.
            if masked_neural_frames:
                neural_frames = masked_neural_frames
            regular_dino_limit = max(16, 96 - min(64, len(masked_dino_frames)))
            if len(dino_frames) > regular_dino_limit:
                dino_indexes = np.linspace(
                    0, len(dino_frames) - 1,
                    regular_dino_limit).round().astype(int)
                dino_frames = [dino_frames[index] for index in dino_indexes]
            if len(masked_dino_frames) > 64:
                indexes = np.linspace(
                    0, len(masked_dino_frames) - 1, 64).round().astype(int)
                masked_dino_frames = [
                    masked_dino_frames[index] for index in indexes]
            if masked_dino_frames:
                dino_frames = masked_dino_frames
            groups.append({
                "path": path,
                "is_video": image is None,
                "descriptors": np.stack(descriptors).astype(np.float32),
                "poses": poses,
                "neural_frames": neural_frames,
                "dino_frames": dino_frames,
                "mask_count": len(reference_masks),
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
        semantic_source_values = None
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
                        semantic_source_values = source_semantic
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
                                    len(groups) >= 3 or has_reference_masks):
                                # Relation/composition can be the user's real
                                # query even when global CLIP appearance is
                                # different (other people, room, clothing or
                                # camera).  For short sources inspect every
                                # sampled second.  Longer sources use a fixed
                                # budget split between semantic leaders and a
                                # uniform temporal cover, preventing the
                                # semantic prefilter from making an entire
                                # valid occurrence unreachable.
                                candidate_budget = 384
                                if len(semantic_raw) <= candidate_budget:
                                    semantic_relation_candidates = np.arange(
                                        len(semantic_raw), dtype=np.int32)
                                else:
                                    half = candidate_budget // 2
                                    semantic_leaders = np.argsort(
                                        semantic_raw)[-half:]
                                    temporal_cover = np.linspace(
                                        0, len(semantic_raw) - 1, half,
                                        dtype=np.int32)
                                    semantic_relation_candidates = np.unique(
                                        np.concatenate((
                                            semantic_leaders,
                                            temporal_cover))).astype(np.int32)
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
        relation_rescue = bool(
            semantic_relation_candidates is not None and
            (pose_semantic_model_available() or dino_model_available()) and
            (len(groups) > 1 or any(group["is_video"] for group in groups) or
             has_reference_masks))
        if best_overall < float(confidence) and not relation_rescue:
            return []
        threshold = max(float(confidence), min(.86, best_overall - .11))

        active = np.flatnonzero(scores >= threshold)
        if not len(active) and not relation_rescue:
            return []
        timing = probe_video_timing(self.source)
        detected_cut_times = None
        groups_found = []
        current = [int(active[0])] if len(active) else []
        max_gap = max(1.25, self.sample_interval * 2.25)
        for index in active[1:] if len(active) else []:
            index = int(index)
            if (self.source_times[index] -
                    self.source_times[current[-1]] <= max_gap):
                current.append(index)
            else:
                groups_found.append(current)
                current = [index]
        if current:
            groups_found.append(current)
        relation_temporal_context = False
        relation_context_refined = False

        # Global semantic embeddings deliberately understand broad concepts.
        # Their remaining finalists are reranked by a tiny pose-trained visual
        # backbone which is substantially more sensitive to multiperson
        # arrangement.  It runs only on candidate peaks and references, never
        # over the full source, so modest computers retain bounded cost.
        if ((len(groups) > 1 or any(group["is_video"] for group in groups) or
             has_reference_masks) and
                (groups_found or relation_rescue) and
                semantic_percentile is not None and
                (pose_semantic_model_available() or dino_model_available())):
            try:
                broad_relation = (
                    semantic_relation_candidates is not None and
                    (any(group["is_video"] for group in groups) or
                     len(groups) >= 3 or has_reference_masks))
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
                decoded_peaks = []
                try:
                    for result_index, peak_index in enumerate(candidate_peaks):
                        capture.set(
                            cv2.CAP_PROP_POS_MSEC,
                            float(self.source_times[peak_index]) * 1000.0)
                        ok, frame = capture.read()
                        if ok and frame is not None:
                            candidate_frames.append(semantic_frame(frame))
                            candidate_results.append(result_index)
                            decoded_peaks.append(peak_index)
                finally:
                    capture.release()
                if candidate_frames:
                    candidate_peaks = decoded_peaks
                    reference_vectors = []
                    candidate_vectors = np.empty((0, 0), dtype=np.float32)
                    if pose_semantic_model_available():
                        with PoseSemanticEncoder(self.acceleration) as encoder:
                            for group in groups:
                                vectors = encoder.encode(
                                    group["neural_frames"], self.stop_cb)
                                reference_vectors.append(vectors)
                            candidate_vectors = encoder.encode(
                                candidate_frames, self.stop_cb)
                    pose_ready = (
                        not pose_semantic_model_available() or
                        len(candidate_vectors) == len(candidate_frames))
                    if pose_ready:
                        pose_relation_rows = []
                        for vectors in reference_vectors:
                            if len(vectors):
                                pose_relation_rows.append(np.max(
                                    vectors @ candidate_vectors.T, axis=0))
                            else:
                                pose_relation_rows.append(None)
                        spatial_relation_rows = []
                        with SemanticEncoder(self.acceleration) as encoder:
                            spatial_references = [
                                encoder.encode_spatial(
                                    group["neural_frames"], self.stop_cb)
                                for group in groups
                            ]
                            spatial_candidates = encoder.encode_spatial(
                                candidate_frames, self.stop_cb)
                        if len(spatial_candidates) == len(candidate_frames):
                            for vectors in spatial_references:
                                if len(vectors):
                                    spatial_relation_rows.append(np.max(
                                        vectors @ spatial_candidates.T,
                                        axis=0))
                                else:
                                    spatial_relation_rows.append(None)
                        dino_relation_rows = [None] * len(groups)
                        if dino_model_available() and not (
                                self.stop_cb and self.stop_cb()):
                            try:
                                def dino_progress(current, total):
                                    if self.preview_cb and current:
                                        preview_index = min(
                                            len(candidate_frames) - 1,
                                            max(0, int(current) - 1))
                                        self.preview_cb(
                                            candidate_frames[preview_index],
                                            "source",
                                            float(self.source_times[
                                                candidate_peaks[preview_index]]))
                                    if self.progress_cb:
                                        self.progress_cb({
                                            "stage": "scene_object",
                                            "current": current,
                                            "total": total,
                                        })

                                with DinoVisualEncoder(
                                        self.acceleration) as encoder:
                                    dino_references = []
                                    for group in groups:
                                        dino_references.append(
                                            encoder.encode_views(
                                                group["dino_frames"],
                                                stop_cb=self.stop_cb))
                                    dino_candidates = encoder.encode_views(
                                        candidate_frames,
                                        progress_cb=dino_progress,
                                        stop_cb=self.stop_cb)
                                if len(dino_candidates) == len(candidate_frames):
                                    for group_index, vectors in enumerate(
                                            dino_references):
                                        if len(vectors):
                                            pairwise = _dino_pairwise_scores(
                                                vectors, dino_candidates)
                                            if group.get("mask_count", 0):
                                                # A masked match must recur in
                                                # several scale/orientation
                                                # views. One generic patch is
                                                # not enough to validate an
                                                # otherwise unrelated scene.
                                                count = min(3, len(pairwise))
                                                dino_relation_rows[group_index] = (
                                                    np.partition(
                                                        pairwise, -count,
                                                        axis=0
                                                    )[-count:].mean(axis=0))
                                            else:
                                                dino_relation_rows[group_index] = (
                                                    np.max(pairwise, axis=0))
                            except Exception as exc:
                                if self.progress_cb:
                                    self.progress_cb({
                                        "stage": "scene_object_fallback",
                                        "error": str(exc),
                                    })
                        relation_rows = []
                        for group_index in range(len(groups)):
                            pose_row = (pose_relation_rows[group_index]
                                        if group_index < len(pose_relation_rows)
                                        else None)
                            spatial_row = (
                                spatial_relation_rows[group_index]
                                if group_index < len(spatial_relation_rows)
                                else None)
                            dino_row = dino_relation_rows[group_index]
                            base_rows = []
                            base_weights = []
                            if spatial_row is not None:
                                base_rows.append(spatial_row)
                                base_weights.append(.60)
                            if pose_row is not None:
                                base_rows.append(pose_row)
                                base_weights.append(.40)
                            base_row = None
                            if base_rows:
                                weights = np.asarray(
                                    base_weights, dtype=np.float32)
                                weights /= np.sum(weights)
                                base_row = np.average(
                                    np.stack(base_rows), axis=0,
                                    weights=weights)
                            if dino_row is not None and base_row is not None:
                                # Different backbones have incompatible raw
                                # cosine scales. Map DINO ranks onto the base
                                # distribution, then permit only an upward
                                # correction. The new object model can recover
                                # a variant but cannot erase an already strong
                                # semantic/composition match.
                                dino_rank = _percentile_ranks(dino_row)
                                calibrated = np.quantile(
                                    base_row, dino_rank).astype(np.float32)
                                relation_rows.append(
                                    base_row + .45 * np.maximum(
                                        0.0, calibrated - base_row))
                            elif base_row is not None:
                                relation_rows.append(base_row)
                            elif dino_row is not None:
                                relation_rows.append(dino_row)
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
                            gate = None
                            # Filter only when this independent model has a
                            # meaningful margin. Near-ties contain no honest
                            # evidence and must not be resolved arbitrarily.
                            if spread >= .025:
                                # Precision is more valuable than recall in a
                                # search result: candidates outside a narrow,
                                # independently measured composition margin
                                # are omitted instead of presented as guesses.
                                # Calibrate the composition model against all
                                # candidates in this source.  A fixed margin
                                # below the single global maximum turns an
                                # occurrence search into a best-frame search;
                                # a robust upper-tail gate retains separate
                                # valid occurrences while still rejecting the
                                # bulk of unrelated material.
                                relation_median = float(np.median(
                                    relation_scores))
                                relation_mad = float(np.median(np.abs(
                                    relation_scores - relation_median)))
                                relation_sigma = max(
                                    1.4826 * relation_mad, 1e-4)
                                upper_tail = float(np.percentile(
                                    relation_scores, 78.0))
                                gate = max(
                                    best_relation - .055,
                                    upper_tail,
                                    relation_median + .65 * relation_sigma)
                                valley = _strong_score_valley(relation_scores)
                                if valley is not None:
                                    gate = min(gate, valley)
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
                                    if detected_cut_times is None:
                                        detected_cut_times = (
                                            self._scene_cut_times(timing))
                                    cut_times = detected_cut_times
                                    relation_clusters = []
                                    for index in accepted_indexes:
                                        crosses_cut = False
                                        if relation_clusters and cut_times:
                                            previous_time = float(
                                                self.source_times[
                                                    relation_clusters[-1][-1]])
                                            current_time = float(
                                                self.source_times[index])
                                            crosses_cut = any(
                                                previous_time < cut <= current_time
                                                for cut in cut_times)
                                        if (relation_clusters and not crosses_cut and
                                                self.source_times[index] -
                                                self.source_times[
                                                    relation_clusters[-1][-1]] <=
                                                max(1.25,
                                                    self.sample_interval * 2.25)):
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
                                        if len(cluster) >= 2
                                    ]
                                    if dense_clusters:
                                        filtered = dense_clusters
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
                                    if broad_relation:
                                        filtered = (
                                            self._refine_local_semantic_context(
                                                filtered, candidate_peaks,
                                                candidate_vectors,
                                                semantic_source_values,
                                                timing))
                                        relation_context_refined = True
                                    groups_found = filtered
                                    relation_temporal_context = broad_relation
                            self._last_scene_relation_scores = (
                                relation_scores.copy())
                            self._last_scene_relation_matrix = (
                                relation_matrix.copy())
                            self._last_scene_relation_candidates = np.asarray(
                                candidate_peaks, dtype=np.int32)
                            self._last_scene_relation_gate = (
                                float(gate) if gate is not None else None)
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
            if relation_temporal_context and not relation_context_refined:
                # Sparse semantic confirmations identify the occurrence, not
                # necessarily its first/last meaningful frame. Add bounded,
                # duration-aware handles so exports contain the surrounding
                # action without reopening the acceptance gate to unrelated
                # candidates.
                context = min(10.0, max(5.0, (end - start) * .15))
                start = max(0.0, start - context)
                end = min(timing.duration, end + context)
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
            # Boundary refinement and adaptive handles must never reopen a
            # neighboring shot. Detect cuts once per search and make this the
            # final authority after every other temporal adjustment.
            if detected_cut_times is None:
                detected_cut_times = self._scene_cut_times(timing)
            start, end = self._clamp_to_detected_shot(
                float(self.source_times[peak_index]), start, end,
                detected_cut_times, timing.duration)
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
        # Independent evidence islands may expand to the same visual shot or
        # land in adjacent shots belonging to one broader scene. Consolidate
        # both cases so export does not fragment one occurrence into many
        # tiny clips merely because the editor changed camera angle.
        results.sort(key=lambda item: item["start_seconds"])
        merged = []
        for item in results:
            if (merged and self._same_export_context(
                    merged[-1], item, semantic_source_values,
                    detected_cut_times)):
                previous = merged[-1]
                if item["confidence"] > previous["confidence"]:
                    previous["peak_seconds"] = item["peak_seconds"]
                previous["start_seconds"] = min(
                    previous["start_seconds"], item["start_seconds"])
                previous["end_seconds"] = max(
                    previous["end_seconds"], item["end_seconds"])
                previous["confidence"] = max(
                    previous["confidence"], item["confidence"])
                previous["reference_files"] = list(dict.fromkeys(
                    previous["reference_files"] + item["reference_files"]))
                previous["evidence_count"] = max(
                    previous["evidence_count"], item["evidence_count"])
            else:
                merged.append(item)
        results = merged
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

    @staticmethod
    def _restoration_ai_fusion(appearance, dino_score, row_median):
        """Add bounded learned evidence without replacing exact matching.

        DINO cosine values vary with the material, so their useful signal is
        primarily relative to the other candidates for the same target frame.
        The small absolute component helps when every classical descriptor is
        weakened by a crop, overlay or colour treatment.  The learned layer
        can move an ambiguous candidate, but can never manufacture a strong
        match from weak numerical evidence by itself.
        """
        appearance = float(appearance)
        relative = float(dino_score) - float(row_median)
        absolute = (float(dino_score) - .62) / .30
        adjustment = float(np.clip(.16 * relative + .018 * absolute,
                                   -.035, .045))
        return float(np.clip(appearance + adjustment, -1.0, 1.0))

    @staticmethod
    def _frames_at_times(path, times, stop_cb=None,
                         size=(448, 252)):
        """Decode a bounded set of exact candidates without retaining video."""
        capture = cv2.VideoCapture(os.fspath(path))
        if not capture.isOpened():
            return {}
        frames = {}
        try:
            for seconds in sorted(set(float(value) for value in times)):
                if stop_cb and stop_cb():
                    return {}
                capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, seconds) * 1000.0)
                ok, frame = capture.read()
                if ok and frame is not None and frame.size:
                    # The learned verifier never renders these frames. Keep a
                    # bounded analysis copy instead of retaining hundreds of
                    # full-resolution images on modest machines.
                    frames[seconds] = cv2.resize(
                        frame, tuple(size), interpolation=cv2.INTER_AREA)
        finally:
            capture.release()
        return frames

    def _rerank_restoration_candidates(self, reference, reference_times,
                                       candidate_rows):
        """Use DINOv2 only to disambiguate a bounded classical shortlist."""
        if (not self.enable_ai_assist or not dino_model_available() or
                not candidate_rows or (self.stop_cb and self.stop_cb())):
            return candidate_rows

        ambiguous = []
        for index, row in enumerate(candidate_rows):
            if len(row) < 2:
                continue
            ordered = sorted(row, key=lambda item: item[1], reverse=True)
            best, runner_up = float(ordered[0][1]), float(ordered[1][1])
            # Preserve decisive exact matches and hopeless noise.  The model
            # exists to resolve the middle where crops/effects confuse the
            # compact descriptor.
            if .55 <= best < .965 and best - runner_up < .14:
                ambiguous.append((best - runner_up, index))
        if not ambiguous:
            return candidate_rows

        # Work stays bounded on long videos. Prefer the most ambiguous rows;
        # the classical temporal alignment still evaluates the full target.
        selected = sorted(ambiguous)[:64]
        selected_indexes = [index for _margin, index in selected]
        selected_times = [reference_times[index] for index in selected_indexes]
        reference_frames = self._frames_at_times(
            reference, selected_times, self.stop_cb)
        source_times = []
        for index in selected_indexes:
            source_times.extend(item[0] for item in candidate_rows[index][:4])
        source_frames = self._frames_at_times(
            self.source, source_times, self.stop_cb)
        if not reference_frames or not source_frames:
            return candidate_rows

        try:
            with DinoVisualEncoder(self.acceleration) as encoder:
                usable_indexes = [
                    index for index in selected_indexes
                    if float(reference_times[index]) in reference_frames]
                unique_source_times = sorted(source_frames)
                if not usable_indexes or not unique_source_times:
                    return candidate_rows
                total_ai_frames = len(usable_indexes) + len(unique_source_times)
                completed_ai_frames = 0

                def ai_progress(current, _total):
                    if self.progress_cb:
                        self.progress_cb({
                            "stage": "restoration_ai",
                            "current": completed_ai_frames + int(current),
                            "total": total_ai_frames,
                        })

                reference_vectors = encoder.encode_views(
                    [reference_frames[float(reference_times[index])]
                     for index in usable_indexes],
                    progress_cb=ai_progress,
                    stop_cb=self.stop_cb)
                completed_ai_frames = len(usable_indexes)
                source_vectors = encoder.encode_views(
                    [source_frames[seconds] for seconds in unique_source_times],
                    progress_cb=ai_progress,
                    stop_cb=self.stop_cb)
                if (len(reference_vectors) != len(usable_indexes) or
                        len(source_vectors) != len(unique_source_times)):
                    return candidate_rows
                source_lookup = {
                    seconds: position
                    for position, seconds in enumerate(unique_source_times)}
                learned = _dino_pairwise_scores(
                    reference_vectors, source_vectors)
                reranked = list(candidate_rows)
                for learned_row, row_index in enumerate(usable_indexes):
                    row = candidate_rows[row_index]
                    available = [
                        (item, source_lookup.get(float(item[0])))
                        for item in row]
                    scores = [float(learned[learned_row, position])
                              for _item, position in available
                              if position is not None]
                    if len(scores) < 2:
                        continue
                    median = float(np.median(scores))
                    fused = []
                    for item, position in available:
                        if position is None:
                            fused.append(item)
                            continue
                        fused.append((
                            item[0], self._restoration_ai_fusion(
                                item[1], learned[learned_row, position], median),
                            *item[2:]))
                    reranked[row_index] = sorted(
                        fused, key=lambda item: item[1], reverse=True)
                if self.progress_cb:
                    self.progress_cb({
                        "stage": "restoration_ai", "current": total_ai_frames,
                        "total": total_ai_frames, "complete": True,
                    })
                return reranked
        except Exception:
            # The AI pack is optional. Missing runtimes, unsupported devices
            # and damaged checkpoints must leave the proven base pipeline
            # fully operational.
            return candidate_rows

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
        candidate_rows = self._rerank_restoration_candidates(
            reference, reference_times, candidate_rows)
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

    def realign_segments(self, reference, segments, radius_seconds=3.0):
        """Correct a context match whose internal source clock is displaced.

        Coarse temporal continuity can select the right shot but the wrong
        moment when motion repeats inside that shot.  Compare several points
        across each segment and accept only a clear, non-edge improvement.
        Reference boundaries never move, so transitions and target duration
        remain authoritative.
        """
        items = list(segments)
        if not items:
            return []
        source_timing = probe_video_timing(self.source)
        reference_timing = probe_video_timing(reference)
        radius = max(.25, float(radius_seconds))
        refined = []
        matched_total = sum(bool(item.matched) for item in items)
        matched_done = 0
        for item in items:
            if self.stop_cb and self.stop_cb():
                return items
            duration = float(item.reference_end - item.reference_start)
            # Fast edits commonly contain 0.25-0.75 s clips. Skipping those
            # allowed a consistent context match to stay displaced for the
            # entire montage. Three interior observations are still enough
            # for the strict median/floor acceptance below.
            if (not item.matched or item.source_start is None or
                    item.source_end is None):
                refined.append(item)
                continue
            if duration < .20:
                refined.append(item)
                matched_done += 1
                if self.progress_cb:
                    self.progress_cb({
                        "stage": "temporal_verify", "current": matched_done,
                        "total": matched_total, "shift": 0.0})
                continue
            source_span = float(item.source_end) - float(item.source_start)
            speed = source_span / max(duration, 1e-9)
            needs_verification = bool(
                float(item.confidence) < .90 or not (.72 <= speed <= 1.40))
            if not needs_verification:
                # Strong ordinary-speed matches already survived coarse,
                # learned and boundary verification. Re-seeking hundreds of
                # frames here adds no information and can starve the desktop.
                refined.append(item)
                matched_done += 1
                if self.progress_cb:
                    self.progress_cb({
                        "stage": "temporal_verify", "current": matched_done,
                        "total": matched_total, "shift": 0.0})
                continue
            margin = min(.30, duration * .15)
            sample_count = max(3, min(7, round(duration / .75)))
            reference_times = np.linspace(
                item.reference_start + margin,
                item.reference_end - margin, sample_count).tolist()
            speed = ((float(item.source_end) - float(item.source_start)) /
                     max(duration, 1e-9))
            expected = [
                float(item.source_start) +
                (seconds - float(item.reference_start)) * speed
                for seconds in reference_times]
            coarse_shifts = np.arange(-radius, radius + .125, .25)
            coarse_shifts = [
                float(shift) for shift in coarse_shifts
                if expected[0] + shift >= 0 and
                expected[-1] + shift <= source_timing.duration]
            if not coarse_shifts:
                refined.append(item)
                continue
            reference_frames = self._frames_at_times(
                reference, reference_times, self.stop_cb, size=(320, 180))
            source_queries = [
                value + shift for shift in coarse_shifts for value in expected]
            source_frames = self._frames_at_times(
                self.source, source_queries, self.stop_cb, size=(320, 180))
            if (len(reference_frames) < 3 or
                    len(source_frames) < len(expected)):
                refined.append(item)
                continue
            reference_descriptors = {
                seconds: frame_descriptor(frame)
                for seconds, frame in reference_frames.items()}
            source_descriptors = {
                seconds: frame_descriptor(frame)
                for seconds, frame in source_frames.items()}

            def shift_score(shift):
                values = []
                for reference_seconds, source_seconds in zip(
                        reference_times, expected):
                    left = reference_descriptors.get(float(reference_seconds))
                    right = source_descriptors.get(float(source_seconds + shift))
                    if left is not None and right is not None:
                        values.append(descriptor_similarity(left, right))
                if len(values) < 3:
                    return -1.0, -1.0
                return float(np.median(values)), float(np.quantile(values, .25))

            scored = [(shift_score(shift), shift) for shift in coarse_shifts]
            (best_median, best_floor), best_shift = max(
                scored, key=lambda value: (value[0][0], value[0][1],
                                           -abs(value[1])))
            baseline = next((score for score, shift in scored
                             if abs(shift) < 1e-9), (-1.0, -1.0))
            baseline_median, baseline_floor = baseline
            at_search_edge = abs(best_shift) >= radius - .01
            improvement = best_median - baseline_median
            floor_improvement = best_floor - baseline_floor
            trustworthy = bool(
                not at_search_edge and best_median >= .78 and
                best_floor >= .58 and
                improvement >= (.025 if baseline_median >= .88 else .045) and
                floor_improvement >= -.015)
            if trustworthy and abs(best_shift) >= .01:
                item = ReconstructionSegment(
                    item.reference_start, item.reference_end,
                    float(item.source_start) + best_shift,
                    float(item.source_end) + best_shift,
                    min(1.0, max(float(item.confidence), best_median)),
                    True, item.mirrored)
            refined.append(item)
            matched_done += 1
            if self.progress_cb:
                self.progress_cb({
                    "stage": "temporal_verify", "current": matched_done,
                    "total": matched_total,
                    "shift": best_shift if trustworthy else 0.0,
                })
        return refined

    @staticmethod
    def matches_to_segments(matches, interval_seconds=1.0,
                            minimum_similarity=0.78,
                            isolated_similarity=0.96):
        """Convert coarse matches into found ranges and black-fill gaps."""
        if not matches:
            return []
        interval = max(0.05, float(interval_seconds))
        supported = [
            item.similarity >= minimum_similarity for item in matches]
        # A crop, flash or edit transition can briefly weaken appearance even
        # while strong frames on both sides prove one continuous source path.
        # Bridge only short, temporally coherent valleys; unrelated candidates
        # and unbounded weak tails remain black-fill segments.
        strong_indexes = [
            index for index, value in enumerate(supported) if value]
        for left_index, right_index in zip(
                strong_indexes, strong_indexes[1:]):
            if right_index - left_index <= 1:
                continue
            left, right = matches[left_index], matches[right_index]
            reference_span = right.reference_seconds - left.reference_seconds
            source_span = right.source_seconds - left.source_seconds
            if (right_index - left_index > 4 or reference_span <= 0 or
                    left.mirrored != right.mirrored or
                    not (-.15 <= source_span / reference_span <= 12.0)):
                continue
            tolerance = max(.50, interval * 3.0)
            coherent = True
            for index in range(left_index + 1, right_index):
                item = matches[index]
                ratio = ((item.reference_seconds - left.reference_seconds) /
                         reference_span)
                expected = left.source_seconds + source_span * ratio
                if (item.mirrored != left.mirrored or
                        abs(item.source_seconds - expected) > tolerance):
                    coherent = False
                    break
            if coherent:
                for index in range(left_index + 1, right_index):
                    supported[index] = True
        segments = []
        current = [(0, matches[0])]

        def compatible(group, indexed_match):
            index, match = indexed_match
            previous_index, previous = group[-1]
            if not supported[previous_index] or not supported[index]:
                return (not supported[previous_index] and
                        not supported[index])
            reference_delta = match.reference_seconds - previous.reference_seconds
            source_delta = match.source_seconds - previous.source_seconds
            if previous.mirrored != match.mirrored or reference_delta <= 0:
                return False
            speed = source_delta / reference_delta
            if not (-.15 <= speed <= 12.0):
                return False
            previous_speeds = []
            for (_left_index, left), (_right_index, right) in zip(
                    group, group[1:]):
                delta_reference = right.reference_seconds - left.reference_seconds
                if delta_reference > 0:
                    previous_speeds.append(
                        (right.source_seconds - left.source_seconds) /
                        delta_reference)
            if not previous_speeds:
                return True
            typical = float(np.median(previous_speeds[-4:]))
            # At dense cadence a source index quantized to the same interval
            # naturally alternates between a repeated sample (0x) and the
            # next sample (1x). Do not mistake that quantization for a cut.
            tolerance = max(1.05 if interval <= .25 else .65,
                            abs(typical) * .55)
            return abs(speed - typical) <= tolerance

        def finish(group):
            indexes = [index for index, _item in group]
            items = [item for _index, item in group]
            found = (
                all(supported[index] for index in indexes) and
                (len(items) > 1 or
                 items[0].similarity >= isolated_similarity))
            confidence = float(np.median(
                [item.similarity for item in items]))
            source_end = None
            if found:
                source_steps = [
                    right.source_seconds - left.source_seconds
                    for left, right in zip(items, items[1:])
                    if right.source_seconds >= left.source_seconds]
                tail_step = (float(np.median(source_steps[-4:]))
                             if source_steps else interval)
                source_end = items[-1].source_seconds + max(.001, tail_step)
            return ReconstructionSegment(
                reference_start=items[0].reference_seconds,
                reference_end=items[-1].reference_seconds + interval,
                source_start=items[0].source_seconds if found else None,
                source_end=source_end,
                confidence=confidence,
                matched=found,
                mirrored=bool(items[0].mirrored) if found else False)

        for indexed_match in enumerate(matches[1:], 1):
            if compatible(current, indexed_match):
                current.append(indexed_match)
            else:
                segments.append(finish(current))
                current = [indexed_match]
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
        source_timing = probe_video_timing(self.source)
        if source_timing.width <= 0 or source_timing.height <= 0:
            raise RuntimeError("The source video resolution is unavailable")
        destination = Path(output).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.ensure_render_space(reference, destination)
        temporary = destination.with_name(
            f".{destination.stem}.{hashlib.sha256(os.urandom(16)).hexdigest()[:12]}.part"
            f"{destination.suffix or '.mp4'}")
        filter_script = temporary.with_suffix(temporary.suffix + ".filters.txt")
        # Restoration rebuilds the target edit from original source frames.
        # The target owns its cuts, duration, timing and audio, while spatial
        # quality belongs to the source. Using the target canvas here would
        # throw away precisely the resolution this mode exists to recover.
        width, height = source_timing.width, source_timing.height
        # Keep the source cadence as well as its spatial resolution. Target
        # timestamps remain authoritative, so its edit duration is reproduced
        # on a higher-quality source frame grid without interpolation.
        fps = source_timing.fps
        filters, labels = [], []
        # The target supplies the authoritative duration, but its frame count
        # belongs to its own cadence. Recalculate on the source FPS grid.
        total_output_frames = max(
            1, int(round(reference_timing.duration * fps)))
        video_delay = max(
            0.0, float(reference_timing.video_start) -
            float(reference_timing.audio_start))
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
            source_start = (float(item.source_start)
                            if item.source_start is not None else -1.0)
            source_end = (float(item.source_end)
                          if item.source_end is not None else -1.0)
            source_duration = source_end - source_start
            source_valid = bool(
                item.matched and 0 <= source_start < source_timing.duration and
                source_end >= source_start)
            if source_valid:
                orientation_filter = "hflip," if item.mirrored else ""
                source_frame_duration = 1.0 / max(source_timing.fps, 1e-9)
                if source_duration < source_frame_duration * .5:
                    # A repeated coarse match represents a freeze/very slow
                    # transition, not an empty interval. Decode one real base
                    # frame and clone it for the target segment duration so
                    # later clips never collapse toward the left.
                    frozen_end = min(
                        source_timing.duration,
                        source_start + source_frame_duration * 1.25)
                    filters.append(
                        f"[0:v]trim=start={source_start:.9f}:end={frozen_end:.9f},"
                        "setpts=PTS-STARTPTS,"
                        f"{orientation_filter}"
                        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
                        f"crop={width}:{height}:(iw-ow)/2:(ih-oh)/2,"
                        f"fps={fps:.12f},"
                        f"tpad=stop_mode=clone:stop_duration="
                        f"{duration + 1 / fps:.9f},"
                        f"trim=end_frame={frame_count},"
                        f"setpts=PTS-STARTPTS[{label}]"
                    )
                else:
                    time_scale = duration / source_duration
                    filters.append(
                        f"[0:v]trim=start={source_start:.9f}:end={source_end:.9f},"
                        f"setpts={time_scale:.12f}*(PTS-STARTPTS),"
                        f"{orientation_filter}"
                        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
                        f"crop={width}:{height}:(iw-ow)/2:(ih-oh)/2,"
                        f"fps={fps:.12f},"
                        f"tpad=stop_mode=clone:stop_duration="
                        f"{duration + 1 / fps:.9f},"
                        f"trim=end_frame={frame_count},"
                        f"setpts=PTS-STARTPTS[{label}]"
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
            # Some hardware encoders accept a successful graph even when an
            # empty final trim branch contributes no frames.  Complete the
            # target clock with black before applying the authoritative frame
            # cap so a Restoration can never silently end early.
            f"tpad=stop_mode=add:stop_duration="
            f"{total_output_frames / fps + 1 / fps:.9f}:color=black,"
            f"trim=end_frame={total_output_frames},"
            f"setpts=PTS-STARTPTS+{video_delay:.9f}/TB[vout]")
        filter_script.write_text(";".join(filters), encoding="utf-8")
        command_base = [
            ffmpeg_path(), "-y", "-v", "error",
            # A graph with hundreds of trim/scale branches can otherwise
            # create a thread pool per branch (observed at >1,400 threads).
            # Two graph workers retain useful parallelism while bounding RAM
            # and preventing the desktop from becoming unresponsive.
            "-filter_complex_threads", "2", "-i", self.source,
            # Normalize copied target audio to zero explicitly, then place the
            # reconstructed first video frame at the target's original
            # audio-to-video offset.
            "-itsoffset", f"{-float(reference_timing.audio_start):.9f}",
            "-i", str(reference),
            "-filter_complex_script", str(filter_script),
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
                # The filter already emits a CFR grid. Passthrough preserves
                # the target's initial audio/video offset without duplicating
                # a synthetic video frame at timestamp zero.
                "-fps_mode", "passthrough",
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
                    rendered_frames = _probe_video_packet_count(temporary)
                    if rendered_frames == total_output_frames:
                        break
                    output_lines.append(
                        "Restoration frame validation failed: expected "
                        f"{total_output_frames}, rendered {rendered_frames}.")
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
        """Create a small comparison proxy normalized to the target clock."""
        destination = Path(output).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.stem}.{hashlib.sha256(os.urandom(16)).hexdigest()[:12]}.part.mp4")
        timing = probe_video_timing(reference)
        video_delay = max(
            0.0, float(timing.video_start) - float(timing.audio_start))
        command = [
            ffmpeg_path(), "-y", "-v", "error", "-i", str(reference),
            "-map", "0:v:0", "-map", "0:a?", "-sn", "-dn",
            "-vf", ("scale=640:360:force_original_aspect_ratio=decrease:"
                    "force_divisible_by=2,"
                    f"setpts=PTS-STARTPTS+{video_delay:.9f}/TB"),
            "-fps_mode", "passthrough", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "24", "-g", "24",
            "-pix_fmt", "yuv420p", "-af", "asetpts=PTS-STARTPTS",
            "-c:a", "aac", "-b:a", "128k",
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

