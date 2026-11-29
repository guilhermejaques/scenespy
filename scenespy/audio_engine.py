"""Audio-driven region detection for the non-destructive editor."""

from __future__ import annotations

import math
import time

import av
import numpy as np


_AUDIO_PROFILES = {
    "Low": {
        "noise_margin": 14.0, "relative_margin": 5.0,
        "onset_margin": 11.0, "min_event": 0.30,
        "merge_gap": 0.35, "pre_roll": 0.20, "post_roll": 0.40,
    },
    "Normal": {
        "noise_margin": 9.0, "relative_margin": 8.0,
        "onset_margin": 8.0, "min_event": 0.18,
        "merge_gap": 0.50, "pre_roll": 0.30, "post_roll": 0.60,
    },
    "High": {
        "noise_margin": 6.0, "relative_margin": 11.0,
        "onset_margin": 5.5, "min_event": 0.08,
        "merge_gap": 0.70, "pre_roll": 0.40, "post_roll": 0.85,
    },
}


def _boolean_runs(values):
    start = None
    for index, value in enumerate(values):
        if value and start is None:
            start = index
        elif not value and start is not None:
            yield start, index
            start = None
    if start is not None:
        yield start, len(values)


def _close_short_gaps(mask, maximum):
    result = np.asarray(mask, dtype=bool).copy()
    if maximum <= 0 or result.size == 0:
        return result
    inverted = ~result
    for start, end in _boolean_runs(inverted):
        if start > 0 and end < len(result) and end - start <= maximum:
            result[start:end] = True
    return result


def _moving_average(values, width):
    width = max(1, int(width))
    values = np.asarray(values, dtype=np.float32)
    if width == 1 or values.size < 2:
        return values.copy()
    left = (width - 1) // 2
    right = width - 1 - left
    padded = np.pad(values, (left, right), mode="edge")
    kernel = np.ones(width, dtype=np.float32) / width
    return np.convolve(padded, kernel, mode="valid")


def detect_audio_regions(levels_db, window_seconds, profile="Normal",
                         threshold_dbfs=None):
    """Return detected half-open time ranges plus auditable level statistics."""
    levels = np.asarray(levels_db, dtype=np.float32)
    if levels.size == 0:
        return [], {"noise_floor_dbfs": -96.0, "threshold_dbfs": -96.0,
                    "peak_dbfs": -96.0}
    profile_name = (profile if profile in {*_AUDIO_PROFILES, "Auto", "Custom"}
                    else "Normal")
    params = dict(_AUDIO_PROFILES[
        "Normal" if profile_name in {"Auto", "Custom"} else profile_name])
    finite = levels[np.isfinite(levels)]
    if finite.size == 0:
        return [], {"noise_floor_dbfs": -96.0, "threshold_dbfs": -96.0,
                    "peak_dbfs": -96.0}
    peak = float(np.max(finite))
    noise = float(np.percentile(finite, 20))
    reference = float(np.percentile(finite, 90))
    dynamic_range = max(0.0, reference - noise)
    if profile_name == "Auto":
        # Quiet recordings and compressed recordings need different margins.
        params = dict(_AUDIO_PROFILES["Normal"])
        params["noise_margin"] = min(14.0, max(5.0, dynamic_range * 0.42))
        params["onset_margin"] = min(10.0, max(4.5, dynamic_range * 0.30))
        params["relative_margin"] = min(10.0, max(5.0, dynamic_range * 0.28))
    threshold = max(
        noise + 3.0,
        min(noise + params["noise_margin"],
            reference - params["relative_margin"]))
    if profile_name == "Custom" and threshold_dbfs is not None:
        threshold = max(-96.0, min(0.0, float(threshold_dbfs)))
    stats = {
        "noise_floor_dbfs": round(noise, 3),
        "threshold_dbfs": round(float(threshold), 3),
        "peak_dbfs": round(peak, 3),
        "dynamic_range_db": round(dynamic_range, 3),
    }
    # Digital silence and near-silent tracks must not become one giant event.
    if peak < -70.0:
        return [], stats
    if dynamic_range < 3.0 and profile_name != "Custom":
        # A consistently loud, heavily compressed track is still meaningful
        # audio.  Treat it as one continuous region instead of mistaking the
        # lack of contrast for digital silence.
        threshold = peak - 3.0
        stats["threshold_dbfs"] = round(threshold, 3)

    smooth_width = max(1, round(0.12 / window_seconds))
    smooth = _moving_average(levels, smooth_width)
    baseline_width = max(3, round(1.5 / window_seconds))
    baseline = _moving_average(smooth, baseline_width)
    active = smooth >= threshold
    onset = (smooth - baseline) >= params["onset_margin"]
    onset_hold = max(1, round(0.30 / window_seconds))
    if np.any(onset):
        active |= np.convolve(
            onset.astype(np.int16), np.ones(onset_hold, dtype=np.int16),
            mode="same") > 0
    active = _close_short_gaps(
        active, max(0, round(params["merge_gap"] / window_seconds)))

    minimum = max(1, round(params["min_event"] / window_seconds))
    filtered = np.zeros_like(active)
    for start, end in _boolean_runs(active):
        strong_peak = float(np.max(levels[start:end])) >= threshold + 3.0
        if end - start >= minimum or strong_peak:
            filtered[start:end] = True

    pre = max(0, round(params["pre_roll"] / window_seconds))
    post = max(0, round(params["post_roll"] / window_seconds))
    padded = np.zeros_like(filtered)
    for start, end in _boolean_runs(filtered):
        padded[max(0, start - pre):min(len(padded), end + post)] = True
    padded = _close_short_gaps(
        padded, max(0, round(params["merge_gap"] / window_seconds)))
    regions = [
        (start * window_seconds, end * window_seconds)
        for start, end in _boolean_runs(padded)
        if end > start
    ]
    return regions, stats


class AudioDetectionEngine:
    """Decode the complete audio stream and identify contextual activity."""

    sample_rate = 16000
    window_seconds = 0.05
    waveform_preview_delay = 0.8

    def __init__(self, video, logbox=None, progressbar=None, previewer=None,
                 profile="Normal", fps=30.0, total_frames=None,
                 audio_stream_index=0, threshold_dbfs=None,
                 waveform_callback=None):
        self.video = str(video)
        self.log = logbox
        self.progress = progressbar
        self.previewer = previewer
        self.profile = profile
        self.fps = max(0.001, float(fps or 0))
        self.total_frames = (None if total_frames is None else
                             max(1, int(total_frames)))
        self.audio_stream_index = max(0, int(audio_stream_index or 0))
        self.threshold_dbfs = threshold_dbfs
        self.waveform_callback = waveform_callback
        self.regions = []
        self.regions_seconds = []
        self.levels_db = []
        self.stats = {}
        self.detected = 0
        self._stop = False
        self._container = None
        self._last_update = 0.0
        self._last_preview = -1.0
        self._published_waveform_levels = 0
        self._started_at = None
        self._ended_at = None

    def stop(self):
        self._stop = True

    def total_time(self):
        if self._started_at is None:
            return "00:00"
        end = self._ended_at or time.time()
        seconds = max(0, round(end - self._started_at))
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def _status(self, text, progress=None):
        if self.progress:
            if text:
                self.progress.after(0, lambda value=text:
                                    self.progress.set_status(value))
            if progress is not None:
                self.progress.after(0, lambda value=progress:
                                    self.progress.update(value))
        if self.log:
            self.log.after(0, lambda: self.log.write_status(
                detected=self.detected, cut=0, eta=""))

    def _preview(self, seconds, duration):
        if not self.previewer or not getattr(self.previewer, "enabled", True):
            return
        ratio = max(0.0, min(1.0, seconds / max(duration, 0.001)))
        if self._last_preview >= 0 and ratio - self._last_preview < 0.015:
            return
        self._last_preview = ratio
        self.previewer.after(
            0, lambda at=seconds: self.previewer.update_position(at))

    def _publish_waveform(self, levels, seconds, duration):
        """Publish only newly decoded windows for a lightweight live graph."""
        if not self.waveform_callback:
            return
        if (self._started_at is None or
                time.time() - self._started_at < self.waveform_preview_delay):
            return
        start = self._published_waveform_levels
        if start >= len(levels):
            return
        chunk = tuple(round(float(value), 1) for value in levels[start:])
        self._published_waveform_levels = len(levels)
        try:
            self.waveform_callback(
                start, chunk, float(seconds), float(duration))
        except Exception:
            # A visual preview must never interrupt the exact analysis.
            pass

    def run(self):
        started = time.perf_counter()
        self._started_at = time.time()
        self._status("Analyzing complete audio track", 0.02)
        try:
            self._container = av.open(self.video)
            video_stream = next(
                (item for item in self._container.streams
                 if item.type == "video"), None)
            if video_stream is not None:
                if video_stream.average_rate:
                    self.fps = max(
                        0.001, float(video_stream.average_rate))
                if self.total_frames is None and video_stream.frames:
                    self.total_frames = max(1, int(video_stream.frames))
            audio_streams = list(self._container.streams.audio)
            if not audio_streams:
                raise RuntimeError("This video does not contain an audio stream")
            if self.audio_stream_index >= len(audio_streams):
                raise RuntimeError(
                    f"Audio track {self.audio_stream_index + 1} is unavailable")
            stream = audio_streams[self.audio_stream_index]
            duration = 0.0
            if self.total_frames:
                duration = self.total_frames / self.fps
            elif self._container.duration:
                duration = float(self._container.duration / av.time_base)
            if duration <= 0 and stream.duration and stream.time_base:
                duration = float(stream.duration * stream.time_base)
            duration = max(duration, self.window_seconds)
            layout = stream.layout.name if stream.layout else "mono"
            resampler = av.AudioResampler(
                format="fltp", layout=layout, rate=self.sample_rate)
            window_samples = max(
                1, round(self.sample_rate * self.window_seconds))
            pending = None
            levels = []
            processed_samples = 0

            def consume(audio_frame):
                nonlocal pending, processed_samples
                if audio_frame is None:
                    return
                samples = np.asarray(
                    audio_frame.to_ndarray(), dtype=np.float32)
                if samples.ndim == 1:
                    samples = samples.reshape(1, -1)
                if pending is not None and pending.size:
                    samples = np.concatenate((pending, samples), axis=1)
                complete = samples.shape[1] // window_samples
                if complete:
                    windows = samples[:, :complete * window_samples].reshape(
                        samples.shape[0], complete, window_samples)
                    # Keep the strongest channel. Summing channels here could
                    # cancel opposite-phase signals before event detection.
                    channel_rms = np.sqrt(np.mean(windows * windows, axis=2))
                    rms = np.max(channel_rms, axis=0)
                    levels.extend((20.0 * np.log10(
                        np.maximum(rms, 1e-9))).clip(-96.0, 0.0).tolist())
                    processed_samples += complete * window_samples
                pending = samples[:, complete * window_samples:].copy()
            for frame in self._container.decode(stream):
                if self._stop:
                    return False
                converted = resampler.resample(frame)
                frames = converted if isinstance(converted, list) else [converted]
                for audio_frame in frames:
                    consume(audio_frame)
                now = time.monotonic()
                if now - self._last_update >= 0.25:
                    self._last_update = now
                    seconds = processed_samples / self.sample_rate
                    ratio = min(1.0, seconds / duration)
                    self._status("Analyzing complete audio track", 0.05 + ratio * 0.72)
                    self._preview(seconds, duration)
                    self._publish_waveform(levels, seconds, duration)
            flushed = resampler.resample(None)
            flush_frames = flushed if isinstance(flushed, list) else [flushed]
            for audio_frame in flush_frames:
                consume(audio_frame)
            if pending is not None and pending.size:
                channel_rms = np.sqrt(np.mean(pending * pending, axis=1))
                rms = float(np.max(channel_rms))
                levels.append(max(-96.0, min(0.0, 20.0 * math.log10(max(rms, 1e-9)))))
            if self._stop:
                return False
            self._publish_waveform(
                levels, processed_samples / self.sample_rate, duration)
            self._preview(duration, duration)
            self._status("Detecting audio events", 0.82)
            self.levels_db = [round(float(value), 1) for value in levels]
            seconds_regions, self.stats = detect_audio_regions(
                self.levels_db, self.window_seconds, self.profile,
                self.threshold_dbfs)
            self.regions_seconds = list(seconds_regions)
            total_frames = self.total_frames or max(1, round(duration * self.fps))
            regions = []
            for start, end in seconds_regions:
                start_frame = max(0, min(total_frames, round(start * self.fps)))
                end_frame = max(start_frame, min(
                    total_frames, round(end * self.fps)))
                if end_frame > start_frame:
                    if regions and start_frame <= regions[-1][1]:
                        regions[-1] = (regions[-1][0], max(regions[-1][1], end_frame))
                    else:
                        regions.append((start_frame, end_frame))
            self.regions = regions
            self.detected = len(regions)
            self.stats["analysis_seconds"] = round(
                time.perf_counter() - started, 6)
            self.stats["windows_analyzed"] = len(levels)
            self.stats["source_duration"] = round(duration, 6)
            self.stats["audio_stream_index"] = self.audio_stream_index
            self.stats["profile"] = self.profile
            self.stats["window_seconds"] = self.window_seconds
            self.stats["requested_threshold_dbfs"] = (
                round(float(self.threshold_dbfs), 3)
                if self.profile == "Custom" and
                self.threshold_dbfs is not None else None)
            self.stats["channels"] = int(stream.channels or 0)
            self.stats["channel_layout"] = layout
            self._status("Preparing detected audio regions", 1.0)
            return True
        finally:
            self._ended_at = time.time()
            if self._container is not None:
                self._container.close()
                self._container = None

