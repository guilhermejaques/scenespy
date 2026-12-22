"""Non-destructive project model shared by the editor UI and exporters."""

from __future__ import annotations

import json
import os
import uuid
from bisect import bisect_left
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path, PurePosixPath


PROJECT_VERSION = 3


@dataclass
class CutEvent:
    frame: int
    source: str = "scene"
    confidence: float | None = None
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    original_frame: int = 0


@dataclass
class FaceEvent:
    start_frame: int
    end_frame: int
    best_frame: int
    crop_file: str = ""
    confidence: float = 0.0
    quality: float = 0.0
    box: list[int] = field(default_factory=list)
    crop_box: list[int] = field(default_factory=list)
    enabled: bool = True
    review_frames: list[dict] = field(default_factory=list)
    original_best_frame: int = 0
    original_box: list[int] = field(default_factory=list)
    original_crop_box: list[int] = field(default_factory=list)
    rejection_reason: str = ""
    auto_included: bool = True
    identity_similarity: float | None = None
    identity_query: str = ""
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)


@dataclass
class SearchResultEvent:
    query_file: str
    frame: int
    confidence: float
    enabled: bool = True
    alternatives: list[dict] = field(default_factory=list)
    original_frame: int = 0
    rank: int = 1
    end_frame: int = 0
    query_files: list[str] = field(default_factory=list)
    evidence_count: int = 1
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)


@dataclass
class MediaItem:
    path: str
    duration: float
    fps: float
    total_frames: int
    width: int = 0
    height: int = 0
    mode: str = "scene"
    sensitivity: str = "Normal"
    interval: int = 10
    acceleration: str = "cpu"
    analyzed: bool = False
    exported: bool = False
    # None distinguishes legacy projects with unknown output size from a
    # measured export which legitimately saved zero bytes.
    exported_bytes: int | None = None
    cuts: list[CutEvent] = field(default_factory=list)
    faces: list[FaceEvent] = field(default_factory=list)
    audio_levels: list[float] = field(default_factory=list, repr=False)
    audio_window_seconds: float = 0.05
    audio_stats: dict = field(default_factory=dict)
    audio_tracks: list[dict] = field(default_factory=list)
    audio_stream_index: int = 0
    audio_threshold_dbfs: float = -30.0
    excluded_segments: list[int] = field(default_factory=list)
    removed_segments: list[int] = field(default_factory=list)
    show_detected_faces: bool = True
    show_saved_faces: bool = True
    show_enabled_audio: bool = True
    show_disabled_audio: bool = True
    variable_frame_rate: bool = False
    frame_times: list[float] = field(default_factory=list, repr=False)
    media_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    reconstruction_action: str = "video"
    search_action: str = "image"
    search_inputs: dict[str, list[str]] = field(default_factory=dict)
    search_masks: dict[str, list[dict]] = field(default_factory=dict)
    search_results: list[SearchResultEvent] = field(default_factory=list)
    show_enabled_search_results: bool = True
    show_disabled_search_results: bool = True
    reconstruction_source_path: str = ""
    reconstruction_reference_path: str = ""
    reconstruction_preview_path: str = ""
    reconstruction_target_proxy_path: str = ""
    reconstruction_segments: list[dict] = field(default_factory=list)
    reconstruction_source_timing: dict = field(default_factory=dict)
    reconstruction_image_match: dict = field(default_factory=dict)
    reconstruction_audio_matches: list[dict] = field(default_factory=list)
    reconstruction_audio_segments: list[dict] = field(default_factory=list)

    def seconds_for_frame(self, frame: int | float) -> float:
        """Map a frame onto the player's canonical media duration."""
        if float(frame) >= self.total_frames:
            # CFR exports cut on exact half-open frame boundaries.  Container
            # duration can follow a slightly longer audio stream, so using it
            # here would make the final timeline clip disagree with the video
            # frames actually exported.  VFR media still needs its probed end
            # duration because the final frame timestamp has no following PTS.
            if self.frame_times:
                return max(0.0, self.duration)
            return max(0.0, self.total_frames / max(self.fps, 0.001))
        if self.frame_times:
            index = max(0, min(int(round(float(frame))),
                               len(self.frame_times) - 1))
            return max(0.0, min(self.duration, self.frame_times[index]))
        return max(0.0, min(self.duration, float(frame) / max(self.fps, 0.001)))

    def frame_for_seconds(self, seconds: int | float) -> int:
        """Map player time back onto the frame-based project model."""
        if self.duration <= 0 or self.fps <= 0:
            return 0
        seconds = max(0.0, min(self.duration, float(seconds)))
        if self.frame_times:
            index = bisect_left(self.frame_times, seconds)
            if index <= 0:
                return 0
            if index >= len(self.frame_times):
                return min(self.total_frames, len(self.frame_times))
            before, after = self.frame_times[index - 1:index + 1]
            return index - 1 if seconds - before < after - seconds else index
        return max(0, min(self.total_frames, round(seconds * self.fps)))

    def normalize_cuts(self) -> None:
        last_frame = max(0, self.total_frames - 1)
        unique = {}
        for event in self.cuts:
            event.frame = max(1, min(int(event.frame), last_frame))
            unique[event.frame] = event
        self.cuts = [unique[frame] for frame in sorted(unique) if frame < self.total_frames]

    def segments(self) -> list[tuple[int, int]]:
        self.normalize_cuts()
        boundaries = [0, *(event.frame for event in self.cuts), self.total_frames]
        return [(start, end) for start, end in zip(boundaries, boundaries[1:]) if end > start]


@dataclass
class ScenespyProject:
    media: list[MediaItem] = field(default_factory=list)
    output_folder: str = ""
    project_path: str = ""
    queue_mode: bool = False
    version: int = PROJECT_VERSION

    def save(self, path: str | os.PathLike | None = None) -> str:
        target = str(path or self.project_path)
        if not target:
            raise ValueError("A project path is required")
        if not target.lower().endswith(".scenespy"):
            target += ".scenespy"
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        payload["project_path"] = target
        project_dir = Path(target).resolve().parent

        def relative_file(value):
            if not value:
                return ""
            try:
                return Path(value).resolve().relative_to(project_dir).as_posix()
            except (OSError, ValueError):
                return ""

        for source, serialized in zip(self.media, payload.get("media", [])):
            relative = relative_file(source.path)
            if relative:
                serialized["project_relative_path"] = relative
            for name in ("reconstruction_source_path",
                         "reconstruction_reference_path"):
                relative = relative_file(getattr(source, name, ""))
                if relative:
                    serialized[f"{name}_relative"] = relative
            serialized["search_input_relative_paths"] = {
                action: [relative_file(value) for value in values]
                for action, values in (source.search_inputs or {}).items()
            }
            for event, face in zip(source.faces, serialized.get("faces", [])):
                relative = relative_file(event.crop_file)
                if relative:
                    face["crop_file_relative"] = relative
        output = str(self.output_folder or "")
        if output:
            try:
                payload["output_folder_relative"] = (
                    Path(output).resolve().relative_to(project_dir).as_posix())
            except (OSError, ValueError):
                pass
        temporary = Path(target).with_name(
            f".{Path(target).name}.{uuid.uuid4().hex}.tmp")
        try:
            with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, indent=2, ensure_ascii=False,
                          allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        self.project_path = target
        return target

    @classmethod
    def load(cls, path: str | os.PathLike) -> "ScenespyProject":
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        project_dir = Path(path).resolve().parent
        media_fields = {item.name for item in fields(MediaItem)}
        cut_fields = {item.name for item in fields(CutEvent)}
        face_fields = {item.name for item in fields(FaceEvent)}
        search_fields = {item.name for item in fields(SearchResultEvent)}

        def resolve_relative(stored, relative, directory=False):
            stored = str(stored or "")
            present = Path(stored).is_dir() if directory else Path(stored).is_file()
            if present or not relative:
                return stored
            candidate = project_dir.joinpath(
                *PurePosixPath(str(relative)).parts).resolve()
            try:
                candidate.relative_to(project_dir)
            except ValueError:
                return stored
            exists = candidate.is_dir() if directory else candidate.is_file()
            return str(candidate) if exists else stored

        media = []
        for item in raw.get("media", []):
            item = dict(item)
            relative = item.pop("project_relative_path", "")
            stored_path = str(item.get("path") or "")
            item["path"] = resolve_relative(stored_path, relative)
            for name in ("reconstruction_source_path",
                         "reconstruction_reference_path"):
                relative = item.pop(f"{name}_relative", "")
                item[name] = resolve_relative(item.get(name), relative)
            path_map = {}
            relative_inputs = item.pop("search_input_relative_paths", {})
            search_inputs = item.get("search_inputs") or {}
            for action, values in list(search_inputs.items()):
                relatives = (relative_inputs.get(action, [])
                             if isinstance(relative_inputs, dict) else [])
                resolved = []
                for index, value in enumerate(values):
                    relative = relatives[index] if index < len(relatives) else ""
                    next_value = resolve_relative(value, relative)
                    path_map[os.path.normcase(os.path.normpath(str(value)))] = (
                        next_value)
                    resolved.append(next_value)
                search_inputs[action] = resolved
            item["search_inputs"] = search_inputs
            for masks in (item.get("search_masks") or {}).values():
                for mask in masks or []:
                    if not isinstance(mask, dict):
                        continue
                    key = os.path.normcase(os.path.normpath(str(
                        mask.get("source") or "")))
                    if key in path_map:
                        mask["source"] = path_map[key]
            for result in item.get("search_results", []):
                key = os.path.normcase(os.path.normpath(str(
                    result.get("query_file") or "")))
                if key in path_map:
                    result["query_file"] = path_map[key]
                result["query_files"] = [
                    path_map.get(
                        os.path.normcase(os.path.normpath(str(value))), value)
                    for value in result.get("query_files", [])]
            if "analyzed" not in item:
                item["analyzed"] = bool(item.get("cuts") or item.get("faces"))
            if "exported" not in item:
                item["exported"] = False
            item["cuts"] = [CutEvent(**{
                key: value for key, value in event.items()
                if key in cut_fields}) for event in item.get("cuts", [])]
            restored_faces = []
            for event in item.get("faces", []):
                event = dict(event)
                relative = event.pop("crop_file_relative", "")
                event["crop_file"] = resolve_relative(
                    event.get("crop_file"), relative)
                restored_faces.append(FaceEvent(**{
                    key: value for key, value in event.items()
                    if key in face_fields}))
            item["faces"] = restored_faces
            item["search_results"] = [SearchResultEvent(**{
                key: value for key, value in event.items()
                if key in search_fields})
                for event in item.get("search_results", [])]
            if item.get("mode") == "search" and item["search_results"]:
                item["cuts"] = [
                    cut for cut in item["cuts"]
                    if cut.source != "image_search"]
            media.append(MediaItem(**{
                key: value for key, value in item.items()
                if key in media_fields}))
        output_folder = str(raw.get("output_folder", "") or "")
        relative_output = raw.get("output_folder_relative")
        output_folder = resolve_relative(
            output_folder, relative_output, directory=True)
        return cls(
            media=media,
            output_folder=output_folder,
            project_path=str(path),
            queue_mode=bool(raw.get("queue_mode", False)),
            version=int(raw.get("version", PROJECT_VERSION)),
        )
