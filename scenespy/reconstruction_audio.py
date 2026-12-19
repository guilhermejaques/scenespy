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
        # Track matching and localized segment alignment happen in the same
        # task. Retain their compact fingerprints so the second stage never
        # decodes long audio tracks again.
        self._fingerprint_memory = {}

    def fingerprint(self, path, track, use_cache=False):
        memory_key = (str(Path(path).resolve()), int(track.stream_index))
        if memory_key in self._fingerprint_memory:
            return self._fingerprint_memory[memory_key]
        cache = None
        if use_cache and self.cache_dir:
            cache = self.cache_dir / (
                f"audio-reconstruction-{_fingerprint_cache_key(path, track.stream_index)}.npz")
            if cache.is_file():
                try:
                    payload = np.load(cache, allow_pickle=False)
                    if int(payload["version"]) == FINGERPRINT_VERSION:
                        result = payload["times"], payload["features"]
                        self._fingerprint_memory[memory_key] = result
                        return result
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
        result = times, features
        self._fingerprint_memory[memory_key] = result
        return result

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
    def align_segment(source_times, source_features,
                      reference_times, reference_features, segment,
                      radius_seconds=.5):
        """Conservatively refine one visual mapping with localized audio.

        Audio may shift an already matched source interval and add a small
        confidence bonus. It can neither create a visual match nor reduce one
        when an edit replaced its soundtrack.
        """
        baseline = AudioReconstructionEngine.score_segment(
            source_times, source_features,
            reference_times, reference_features, segment)
        if (not segment.matched or baseline.windows < 3 or
                not len(source_times) or not len(reference_times)):
            return segment, baseline, 0.0
        hop = HOP_SAMPLES / FINGERPRINT_RATE
        maximum = max(hop, float(radius_seconds))
        shifts = np.arange(-maximum, maximum + hop * .5, hop)
        candidates = []
        source_limit = float(source_times[-1]) + WINDOW_SAMPLES / FINGERPRINT_RATE
        for raw_shift in shifts:
            shift = float(raw_shift)
            if (float(segment.source_start) + shift < 0 or
                    float(segment.source_end) + shift > source_limit):
                continue
            shifted = type(segment)(
                segment.reference_start, segment.reference_end,
                segment.source_start + shift, segment.source_end + shift,
                segment.confidence, segment.matched, segment.mirrored)
            evidence = AudioReconstructionEngine.score_segment(
                source_times, source_features,
                reference_times, reference_features, shifted)
            candidates.append((evidence.coverage, evidence.similarity,
                               -abs(shift), shift, evidence, shifted))
        if not candidates:
            return segment, baseline, 0.0
        _coverage, _similarity, _distance, shift, evidence, shifted = max(
            candidates, key=lambda item: item[:3])
        coverage_gain = evidence.coverage - baseline.coverage
        similarity_gain = evidence.similarity - baseline.similarity
        trustworthy_shift = bool(
            evidence.windows >= 3 and
            evidence.similarity >= .82 and evidence.coverage >= .50 and
            (abs(shift) < hop * .5 or
             (float(segment.confidence) < .90 and
              abs(shift) < maximum - hop * .25)) and
            (abs(shift) < hop * .5 or
             coverage_gain >= .12 or similarity_gain >= .06))
        chosen = shifted if trustworthy_shift else segment
        chosen_evidence = evidence if trustworthy_shift else baseline
        applied_shift = shift if trustworthy_shift else 0.0
        bonus = 0.0
        if chosen_evidence.classification == "related":
            bonus = min(.04, .015 + .025 * chosen_evidence.coverage)
        elif chosen_evidence.classification == "partial":
            bonus = min(.015, .006 + .012 * chosen_evidence.coverage)
        if bonus:
            chosen = type(segment)(
                chosen.reference_start, chosen.reference_end,
                chosen.source_start, chosen.source_end,
                min(1.0, float(chosen.confidence) + bonus),
                chosen.matched, chosen.mirrored)
        return chosen, chosen_evidence, applied_shift

    def refine_visual_segments(self, reference, segments, track_matches):
        """Fuse the strongest safe localized audio evidence into segments."""
        items = list(segments)
        if not items or not track_matches:
            return items, []
        source_tracks = {item.stream_index: item
                         for item in probe_audio_tracks(self.source)}
        reference_tracks = {item.stream_index: item
                            for item in probe_audio_tracks(reference)}
        track_data = []
        for match in track_matches:
            source_track = source_tracks.get(int(match.source_stream))
            reference_track = reference_tracks.get(int(match.reference_stream))
            if source_track is None or reference_track is None:
                continue
            source_times, source_features = self.fingerprint(
                self.source, source_track, use_cache=True)
            reference_times, reference_features = self.fingerprint(
                reference, reference_track, use_cache=False)
            if len(source_features) and len(reference_features):
                track_data.append((
                    match, source_times, source_features,
                    reference_times, reference_features))
        if not track_data:
            return items, []
        refined, audit = [], []
        for index, segment in enumerate(items):
            if self.stop_cb and self.stop_cb():
                return items, []
            candidates = []
            for match, source_times, source_features, reference_times, reference_features in track_data:
                aligned, evidence, shift = self.align_segment(
                    source_times, source_features,
                    reference_times, reference_features, segment)
                candidates.append((
                    evidence.coverage, evidence.similarity,
                    float(match.coverage), aligned, evidence, shift, match))
            best = max(candidates, key=lambda item: item[:3])
            _coverage, _similarity, _track_coverage, aligned, evidence, shift, match = best
            refined.append(aligned)
            audit.append({
                "segment": index + 1,
                "reference_start": float(segment.reference_start),
                "reference_end": float(segment.reference_end),
                "classification": evidence.classification,
                "similarity": float(evidence.similarity),
                "coverage": float(evidence.coverage),
                "windows": int(evidence.windows),
                "source_adjustment_seconds": float(shift),
                "reference_stream": int(match.reference_stream),
                "source_stream": int(match.source_stream),
            })
            if self.progress_cb:
                self.progress_cb({
                    "stage": "audio_alignment", "current": index + 1,
                    "total": len(items)})
        return refined, audit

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

