"""Streaming acoustic fingerprints for reconstruction alignment.

Audio evidence is kept separate from rendering: it may confirm visual matches
and select related tracks, but uncertain audio never damages the edit audio.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .shared import (CREATE_NO_WINDOW, external_process_env, ffmpeg_path,
                     ffprobe_path, register_child_process,
                     unregister_child_process)


FINGERPRINT_VERSION = 1
FINGERPRINT_RATE = 8000
WINDOW_SAMPLES = 4096
HOP_SAMPLES = 2000
FREQUENCY_BANDS = 32


@dataclass(frozen=True)
class AudioTrackInfo:
    stream_index: int
    audio_index: int
    codec: str
    sample_rate: int
    channels: int
    language: str = ""
    title: str = ""


@dataclass(frozen=True)
class AudioTrackMatch:
    reference_stream: int
    source_stream: int
    similarity: float
    coverage: float
    offset_seconds: float


@dataclass(frozen=True)
class AudioSegmentEvidence:
    reference_start: float
    reference_end: float
    similarity: float
    coverage: float
    windows: int

    @property
    def classification(self):
        if self.similarity >= .82 and self.coverage >= .50:
            return "related"
        if self.similarity >= .65 and self.coverage >= .25:
            return "partial"
        return "independent"


def probe_audio_tracks(path):
    command = [
        ffprobe_path(), "-v", "error", "-select_streams", "a",
        "-show_entries", (
            "stream=index,codec_name,sample_rate,channels:"
            "stream_tags=language,title"),
        "-of", "json", str(path),
    ]
    completed = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL, env=external_process_env(),
        creationflags=CREATE_NO_WINDOW, check=False)
    if completed.returncode:
        raise RuntimeError(completed.stderr.decode(errors="replace").strip() or
                           "FFprobe could not inspect audio tracks")
    payload = json.loads(completed.stdout.decode("utf-8"))
    tracks = []
    for audio_index, stream in enumerate(payload.get("streams") or []):
        tags = stream.get("tags") or {}
        tracks.append(AudioTrackInfo(
            stream_index=int(stream.get("index") or 0),
            audio_index=audio_index,
            codec=str(stream.get("codec_name") or ""),
            sample_rate=int(stream.get("sample_rate") or 0),
            channels=int(stream.get("channels") or 0),
            language=str(tags.get("language") or ""),
            title=str(tags.get("title") or ""),
        ))
    return tracks


def _band_edges():
    frequencies = np.fft.rfftfreq(WINDOW_SAMPLES, 1.0 / FINGERPRINT_RATE)
    edges_hz = np.geomspace(55.0, FINGERPRINT_RATE / 2.0, FREQUENCY_BANDS + 1)
    return frequencies, edges_hz


_FFT_FREQUENCIES, _BAND_EDGES = _band_edges()
_WINDOW = np.hanning(WINDOW_SAMPLES).astype(np.float32)


def spectral_fingerprint(samples):
    """Gain-invariant spectral shape for one overlapping audio window."""
    values = np.asarray(samples, dtype=np.float32)
    if len(values) != WINDOW_SAMPLES:
        raise ValueError(f"Expected {WINDOW_SAMPLES} audio samples")
    values = values - float(values.mean())
    spectrum = np.abs(np.fft.rfft(values * _WINDOW)).astype(np.float32) ** 2
    bands = np.empty(FREQUENCY_BANDS, dtype=np.float32)
    for index in range(FREQUENCY_BANDS):
        selected = ((_FFT_FREQUENCIES >= _BAND_EDGES[index]) &
                    (_FFT_FREQUENCIES < _BAND_EDGES[index + 1]))
        bands[index] = float(spectrum[selected].mean()) if selected.any() else 0.0
    feature = np.log1p(bands)
    feature -= float(feature.mean())
    norm = float(np.linalg.norm(feature))
    if norm > 1e-8:
        feature /= norm
    return feature


def stream_fingerprints(path, stream_index, stop_cb=None, progress_cb=None):
    """Decode one track to mono PCM while retaining only a small overlap."""
    command = [
        ffmpeg_path(), "-v", "error", "-i", str(path),
        "-map", f"0:{int(stream_index)}", "-vn", "-sn", "-dn",
        "-ac", "1", "-ar", str(FINGERPRINT_RATE),
        "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL, env=external_process_env(),
        creationflags=CREATE_NO_WINDOW)
    register_child_process(process)
    buffer = np.empty(0, dtype=np.float32)
    features, times = [], []
    consumed = 0
    try:
        while True:
            if stop_cb and stop_cb():
                process.terminate()
                break
            raw = process.stdout.read(64 * 1024)
            if not raw:
                break
            chunk = np.frombuffer(raw, dtype="<f4")
            buffer = np.concatenate((buffer, chunk))
            while len(buffer) >= WINDOW_SAMPLES:
                features.append(spectral_fingerprint(buffer[:WINDOW_SAMPLES]))
                times.append(consumed / FINGERPRINT_RATE)
                buffer = buffer[HOP_SAMPLES:]
                consumed += HOP_SAMPLES
            if progress_cb and len(features) % 100 == 0:
                progress_cb({"stage": "audio_fingerprint",
                             "windows": len(features),
                             "seconds": consumed / FINGERPRINT_RATE})
        return_code = process.wait()
        if return_code and not (stop_cb and stop_cb()):
            error = process.stderr.read().decode(errors="replace").strip()
            raise RuntimeError(error or "FFmpeg could not decode the audio track")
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
    if not features:
        return (np.empty(0, dtype=np.float64),
                np.empty((0, FREQUENCY_BANDS), dtype=np.float32))
    return np.asarray(times, dtype=np.float64), np.stack(features).astype(np.float32)


def _fingerprint_cache_key(path, stream_index):
    resolved = Path(path).resolve()
    stat = resolved.stat()
    value = (f"{resolved}|{stat.st_size}|{stat.st_mtime_ns}|"
             f"{stream_index}|{FINGERPRINT_VERSION}")
    return hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()


class AudioReconstructionEngine:
    def __init__(self, source, cache_dir=None, stop_cb=None, progress_cb=None):
        self.source = str(Path(source).resolve())
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else None
        self.stop_cb = stop_cb
        self.progress_cb = progress_cb

    def fingerprint(self, path, track, use_cache=False):
        cache = None
        if use_cache and self.cache_dir:
            cache = self.cache_dir / (
                f"audio-reconstruction-{_fingerprint_cache_key(path, track.stream_index)}.npz")
            if cache.is_file():
                try:
                    payload = np.load(cache, allow_pickle=False)
                    if int(payload["version"]) == FINGERPRINT_VERSION:
                        return payload["times"], payload["features"]
                except Exception:
                    pass
        times, features = stream_fingerprints(
            path, track.stream_index, self.stop_cb, self.progress_cb)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, version=FINGERPRINT_VERSION,
                                times=times, features=features)
            os.replace(temporary, cache)
        return times, features

    @staticmethod
    def compare_tracks(source_times, source_features,
                       reference_times, reference_features):
        if not len(source_features) or not len(reference_features):
            return 0.0, 0.0, 0.0
        best_scores, offsets = [], []
        # Chunking bounds the temporary similarity matrix for long media.
        for start in range(0, len(reference_features), 256):
            reference_chunk = reference_features[start:start + 256]
            similarities = reference_chunk @ source_features.T
            indices = np.argmax(similarities, axis=1)
            scores = similarities[np.arange(len(indices)), indices]
            best_scores.extend(float(value) for value in scores)
            offsets.extend(
                float(source_times[index] - reference_times[start + row])
                for row, index in enumerate(indices))
        scores = np.asarray(best_scores)
        strong = scores >= .82
        similarity = float(np.median(scores))
        coverage = float(strong.mean())
        offset = float(np.median(np.asarray(offsets)[strong])) if strong.any() else 0.0
        return similarity, coverage, offset

    def match_tracks(self, reference):
        source_tracks = probe_audio_tracks(self.source)
        reference_tracks = probe_audio_tracks(reference)
        source_data = {
            track.stream_index: self.fingerprint(self.source, track, use_cache=True)
            for track in source_tracks
        }
        results = []
        for reference_track in reference_tracks:
            reference_times, reference_features = self.fingerprint(
                reference, reference_track, use_cache=False)
            candidates = []
            for source_track in source_tracks:
                source_times, source_features = source_data[source_track.stream_index]
                similarity, coverage, offset = self.compare_tracks(
                    source_times, source_features,
                    reference_times, reference_features)
                candidates.append(AudioTrackMatch(
                    reference_track.stream_index, source_track.stream_index,
                    similarity, coverage, offset))
            if candidates:
                results.append(max(
                    candidates,
                    key=lambda item: (item.coverage, item.similarity)))
        return results

    @staticmethod
    def score_segment(source_times, source_features,
                      reference_times, reference_features, segment,
                      strong_similarity=.82):
        """Score audio along one visual segment's own time transformation."""
        if (not segment.matched or not len(source_features) or
                not len(reference_features)):
            return AudioSegmentEvidence(
                segment.reference_start, segment.reference_end, 0.0, 0.0, 0)
        selected = np.flatnonzero(
            (reference_times >= segment.reference_start) &
            (reference_times < segment.reference_end))
        if not len(selected):
            return AudioSegmentEvidence(
                segment.reference_start, segment.reference_end, 0.0, 0.0, 0)
        reference_duration = max(
            1e-9, segment.reference_end - segment.reference_start)
        source_duration = segment.source_end - segment.source_start
        scores = []
        for reference_index in selected:
            relative = ((reference_times[reference_index] - segment.reference_start) /
                        reference_duration)
            expected = segment.source_start + relative * source_duration
            insertion = int(np.searchsorted(source_times, expected))
            candidates = [index for index in (insertion - 1, insertion)
                          if 0 <= index < len(source_times)]
            if not candidates:
                continue
            source_index = min(
                candidates, key=lambda index: abs(source_times[index] - expected))
            scores.append(float(
                reference_features[reference_index] @ source_features[source_index]))
        if not scores:
            return AudioSegmentEvidence(
                segment.reference_start, segment.reference_end, 0.0, 0.0, 0)
        values = np.asarray(scores, dtype=np.float32)
        return AudioSegmentEvidence(
            segment.reference_start, segment.reference_end,
            float(np.median(values)),
            float((values >= strong_similarity).mean()), len(values))

