from .shared import *
from . import shared as shared
import queue


class _FramePrefetcher:
    """Read a few ordered frames ahead while a GPU processes the current one."""
    _END = object()

    def __init__(self, capture, stop_cb, capacity=2):
        self.capture = capture
        self.stop_cb = stop_cb
        self.items = queue.Queue(maxsize=max(1, int(capacity)))
        self.cancelled = threading.Event()
        self.decode_seconds = 0.0
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _put(self, item):
        while not self.cancelled.is_set() and not self.stop_cb():
            try:
                self.items.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _run(self):
        try:
            while not self.cancelled.is_set() and not self.stop_cb():
                started = time.perf_counter()
                ret, frame = self.capture.read()
                self.decode_seconds += time.perf_counter() - started
                if not ret:
                    break
                if not self._put(frame):
                    return
        except Exception as error:
            self.error = error
        finally:
            self._put(self._END)

    def read(self):
        while True:
            if self.stop_cb():
                return False, None
            try:
                item = self.items.get(timeout=0.05)
            except queue.Empty:
                if not self.thread.is_alive():
                    if self.error is not None:
                        raise self.error
                    return False, None
                continue
            if item is self._END:
                if self.error is not None:
                    raise self.error
                return False, None
            return True, item

    def close(self):
        self.cancelled.set()
        self.thread.join(timeout=1.0)


def draw_face_marker(frame, box, color=(0, 255, 0)):
    """Draw a cheap high-contrast face marker: black keyline + color."""
    if frame is None or len(box or ()) != 4:
        return
    x1, y1, x2, y2 = (int(value) for value in box)
    cv2.rectangle(frame, (x1 + 1, y1 + 1), (x2 + 1, y2 + 1),
                  (0, 0, 0), 2)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)


class FaceDetectionEngine:
    """Detects and saves representative face crops from a video. Pipeline Face Detection!"""
    def __init__(self, video, output, logbox=None, progressbar=None,
                 previewer=None, profile="Normal", accel="cpu", preview_enabled=True,
                 reset_frames=None, keep_rejected=False, face_callback=None,
                 pipeline_timings=None, identity_images=None,
                 identity_masks=None,
                 identity_threshold=0.45):
        self.video = video
        self.output = output
        self.log = logbox
        self.progress = progressbar
        self.previewer = previewer
        self.preview_enabled = preview_enabled
        self.reset_frames = {int(frame) for frame in (reset_frames or []) if int(frame) > 0}
        self.keep_rejected = bool(keep_rejected)
        self.face_callback = face_callback
        self._ui_alive = True
        self._last_eta_update = 0

        self.profile = profile
        self.requested_accel = accel
        self.accel = accel
        self.acceleration_fallback_reason = None
        self._stop = False
        self._start_time = None
        self._end_time = None
        self.detected = 0
        self.done = 0
        self._face_ratio = 0.0
        self._saved_faces = []
        self._face_candidates = []
        self._output_dir = None
        self._stage_timings = dict(pipeline_timings or {})
        self.identity_images = [
            os.path.abspath(path) for path in (identity_images or []) if path]
        self.identity_masks = [
            dict(mask) for mask in (identity_masks or [])
            if isinstance(mask, dict)]
        self.identity_threshold = float(identity_threshold)
        self.identity_references = []
        self.face_recognizer = None
        self.appearance_tracking = False

        self.device = None
        self.model = None
        self.mp_face = None
        self.torch = None
        self.YOLO = None
        self.mp = None

        profile_configs = {
            "Low": {"conf": 0.45, "min_size": 64, "ttl": 0.6,
                    "min_frames": 0.35, "min_valid_ratio": 0.65, "min_sharpness": 10,
                    "min_quality": 0.42, "strong_conf": 0.78},
            "Normal": {"conf": 0.35, "min_size": 40, "ttl": 1.2,
                       "min_frames": 0.30, "min_valid_ratio": 0.40, "min_sharpness": 4,
                       "min_quality": 0.30, "strong_conf": 0.62},
            "High": {"conf": 0.22, "min_size": 24, "ttl": 2.5,
                     "min_frames": 0.12, "min_valid_ratio": 0.18, "min_sharpness": 2,
                     "min_quality": 0.18, "strong_conf": 0.38},
        }
        if profile not in profile_configs:
            available = ", ".join(profile_configs)
            raise ValueError(
                f"Unsupported face sensitivity: {profile!r}. "
                f"Choose one of: {available}.")
        self.profile_cfg = profile_configs[profile]

        self.last_preview = 0
        self._cap = None

    @property
    def identity_mode(self):
        return bool(self.identity_images)

    def _publish_face_candidate(self, metadata):
        """Publish one finalized track without making UI failures fatal."""
        if not self.face_callback or self._stop or not self._ui_alive:
            return
        try:
            self.face_callback(dict(metadata))
        except Exception as error:
            if DEBUG:
                print(f"[DEBUG] Failed to publish face candidate: {error}")

    def _load_deps(self):
        """Load heavy dependencies on worker thread to avoid blocking UI."""
        if self._stop:
            return
        if not _ensure_torch():
            detail = shared.runtime_import_error_message("torch")
            if detail:
                raise RuntimeError("Face detection requires PyTorch.\n\n" + detail)
            raise RuntimeError(
                "Face detection requires PyTorch, but it was not found.\n\n"
                f"AI pack folder: {shared.AI_PACK_DIR}\n"
                "Reinstall Scenespy with an internet connection, restart the app, "
                "and then try again."
            )
        if self._stop:
            return

        YOLO = _ensure_yolo()
        if YOLO is None:
            detail = shared.runtime_import_error_message("ultralytics")
            if detail:
                raise RuntimeError("Face detection requires ultralytics.\n\n" + detail)
            raise RuntimeError("ultralytics package not found.")
        if self._stop:
            return

        mp = _ensure_mediapipe()
        if self._stop:
            return

        self.torch = shared.torch
        self.YOLO = YOLO
        self.mp = mp

        use_cuda = self.accel == "nvidia" and self.torch.cuda.is_available()
        mps_backend = getattr(
            getattr(self.torch, "backends", None), "mps", None)
        use_mps = (
            self.accel == "apple" and mps_backend is not None and
            mps_backend.is_available())
        if use_cuda:
            self.device = "cuda:0"
        elif use_mps:
            self.device = "mps"
        else:
            if self.accel != "cpu":
                self.acceleration_fallback_reason = (
                    f"{self.accel} inference backend is not available")
            self.device = "cpu"
            self.accel = "cpu"

        self.model = YOLO(MODEL_FILE)
        if self._stop:
            return
        if self.device != "cpu":
            try:
                # Validate this exact model/backend before opening the source
                # video or creating any output. Unsupported GPU operations then
                # fall back cleanly instead of leaving a partial project.
                self.model.predict(
                    np.zeros((64, 64, 3), dtype=np.uint8),
                    conf=self.profile_cfg["conf"], iou=0.45, imgsz=640,
                    device=self.device, half=use_cuda, verbose=False)
            except Exception as error:
                self.acceleration_fallback_reason = (
                    str(error).strip()[:500] or
                    f"The face model is not compatible with {self.device}")
                self.accel = "cpu"
                self.device = "cpu"
                self.model = YOLO(MODEL_FILE)

        if mp is not None:
            self.mp_face = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False, max_num_faces=2, refine_landmarks=True,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
        # SFace is a silent appearance assistant for ordinary Face Detection
        # only when the optional visual AI pack is present.  Find Faces keeps
        # its existing mandatory identity behavior.  Any auxiliary failure is
        # a no-op and must never prevent the base detector from running.
        if not self.identity_mode:
            try:
                from .semantic_engine import semantic_model_available
                self.appearance_tracking = bool(
                    semantic_model_available() and
                    os.path.isfile(SFACE_MODEL_FILE))
            except Exception:
                self.appearance_tracking = False
        if self.identity_mode or self.appearance_tracking:
            if not os.path.isfile(SFACE_MODEL_FILE):
                if self.identity_mode:
                    raise RuntimeError(
                        "Find Faces requires the bundled SFace recognition model.\n\n"
                        f"Missing file: {SFACE_MODEL_FILE}")
                self.appearance_tracking = False
            else:
                try:
                    self.face_recognizer = cv2.FaceRecognizerSF.create(
                        SFACE_MODEL_FILE, "")
                except Exception:
                    if self.identity_mode:
                        raise
                    self.appearance_tracking = False
                    self.face_recognizer = None
        if self.identity_mode:
            # Evita trocar rostos durante o rastreamento.
            self.appearance_tracking = True
            self.identity_references = self._load_identity_references()
            if not self.identity_references:
                raise RuntimeError(
                    "No clear face was found in the selected reference images.")

    @staticmethod
    def _recognition_crop(face):
        """Normalize a detected face without stretching its geometry."""
        if face is None or face.size == 0:
            return None
        height, width = face.shape[:2]
        side = max(height, width)
        canvas = np.zeros((side, side, 3), dtype=np.uint8)
        y = (side - height) // 2
        x = (side - width) // 2
        canvas[y:y + height, x:x + width] = face
        return cv2.resize(canvas, (112, 112), interpolation=(
            cv2.INTER_AREA if side > 112 else cv2.INTER_CUBIC))

    def _identity_feature(self, face):
        normalized = self._recognition_crop(face)
        if normalized is None or self.face_recognizer is None:
            return None
        try:
            feature = self.face_recognizer.feature(normalized)
            norm = float(np.linalg.norm(feature))
            return feature / norm if norm > 1e-8 else None
        except Exception:
            return None

    def _aligned_identity_face(self, image, box, keypoints, confidence=1.0):
        """Align a YOLO face to SFace's canonical five-point geometry."""
        if image is None or image.size == 0:
            return None
        x1, y1, x2, y2 = [float(value) for value in box]
        points = np.asarray(keypoints, dtype=np.float32).reshape(-1, 2)
        if len(points) >= 5 and self.face_recognizer is not None:
            # Mantem a ordem esperada pelo SFace.
            ordered = points[:5].reshape(-1)
            face_row = np.array([[
                x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1),
                *ordered.tolist(), float(confidence)]], dtype=np.float32)
            try:
                aligned = self.face_recognizer.alignCrop(image, face_row)
                if aligned is not None and aligned.size:
                    return aligned
            except Exception:
                pass
        height, width = image.shape[:2]
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(width, int(x2)), min(height, int(y2))
        return self._recognition_crop(image[iy1:iy2, ix1:ix2])

    def _load_identity_references(self):
        from .reconstruction_engine import _rasterize_reference_mask

        references = []
        for path in self.identity_images:
            image = cv2.imread(path)
            if image is None or image.size == 0:
                continue
            results = self.model.predict(
                image, conf=0.22, iou=0.45, imgsz=800,
                device=self.device, half=self.device.startswith("cuda"),
                verbose=False)[0]
            candidates = []
            keypoints_xy = (results.keypoints.xy if
                            results.keypoints is not None else None)
            for index, box in enumerate(results.boxes.xyxy):
                x1, y1, x2, y2 = map(int, box.squeeze().tolist())
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
                face = image[y1:y2, x1:x2]
                if face.size == 0:
                    continue
                confidence = 1.0
                try:
                    confidence = float(results.boxes.conf[index].item())
                except Exception:
                    pass
                area = max(1, (x2 - x1) * (y2 - y1))
                points = ([] if keypoints_xy is None else
                          keypoints_xy[index].detach().cpu().numpy())
                aligned = self._aligned_identity_face(
                    image, (x1, y1, x2, y2), points, confidence)
                candidates.append({
                    "quality": area * confidence,
                    "aligned": aligned,
                    "box": (x1, y1, x2, y2),
                })
            if not candidates:
                continue
            key = os.path.normcase(os.path.abspath(os.path.normpath(path)))
            masks = [
                mask for mask in self.identity_masks
                if os.path.normcase(os.path.abspath(os.path.normpath(
                    str(mask.get("source") or "")))) == key
            ]
            selected = []
            if masks:
                used = set()
                for mask in masks:
                    raster = _rasterize_reference_mask(
                        mask, image.shape[1], image.shape[0])
                    ranked = []
                    for candidate_index, candidate in enumerate(candidates):
                        priority = self._masked_face_priority(
                            raster, candidate["box"])
                        if priority > .02:
                            ranked.append((
                                priority, candidate["quality"],
                                candidate_index))
                    if ranked:
                        candidate_index = max(ranked)[2]
                        if candidate_index not in used:
                            used.add(candidate_index)
                            selected.append((candidate_index, mask))
            else:
                selected.append((max(
                    range(len(candidates)),
                    key=lambda index: candidates[index]["quality"]), None))

            for candidate_index, mask in selected:
                feature = self._identity_feature(
                    candidates[candidate_index]["aligned"])
                if feature is not None:
                    references.append({
                        "file": path,
                        "feature": feature,
                        "mask_id": (str(mask.get("mask_id") or "")
                                    if mask else ""),
                    })
        return references

    @staticmethod
    def _masked_face_priority(mask, box):
        """Measure how deliberately one painted region selects a face box."""
        if mask is None or not getattr(mask, "size", 0):
            return 0.0
        height, width = mask.shape[:2]
        x1, y1, x2, y2 = [int(value) for value in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        selected = mask >= 32
        mask_area = int(np.count_nonzero(selected))
        overlap = int(np.count_nonzero(selected[y1:y2, x1:x2]))
        if not mask_area or not overlap:
            return 0.0
        face_area = max(1, (x2 - x1) * (y2 - y1))
        face_coverage = overlap / face_area
        mask_precision = overlap / mask_area
        center_selected = float(bool(selected[
            min(height - 1, (y1 + y2) // 2),
            min(width - 1, (x1 + x2) // 2)]))
        return float(
            .55 * face_coverage + .35 * mask_precision + .10 * center_selected)

    def _identity_match(self, track):
        scored_by_sample = []
        for sample_index, sample in enumerate(
                track.get("identity_samples", [])):
            feature = self._identity_feature(sample[1])
            if feature is None:
                continue
            sample_scores = []
            for reference in self.identity_references:
                similarity = float(np.dot(feature.reshape(-1),
                                          reference["feature"].reshape(-1)))
                sample_scores.append((similarity, reference))
            if sample_scores:
                scored_by_sample.append((sample_index, sample_scores))
        if not scored_by_sample:
            return None
        # Confirma a identidade em mais de um frame.
        candidates = []
        for reference_index, reference in enumerate(self.identity_references):
            observations = sorted(
                ((sample_scores[reference_index][0], sample_index)
                 for sample_index, sample_scores in scored_by_sample),
                reverse=True)
            if len(observations) < 2:
                continue
            strongest, strongest_sample = observations[0]
            corroboration = observations[1][0]
            candidates.append((corroboration, strongest,
                               strongest_sample, reference))
        if not candidates:
            return None
        corroboration, best_score, best_sample, best_reference = max(
            candidates, key=lambda item: (item[0], item[1]))
        if (best_score < self.identity_threshold or
                corroboration < self.identity_threshold - .03):
            return None
        return best_score, best_reference["file"], best_sample

    def stop(self):
        self._stop = True
        self._ui_alive = False
        try:
            if self._cap:
                self._cap.release()
        except Exception:
            pass
        self._cap = None

    def disable_preview(self):
        self.preview_enabled = False

    def total_time(self):
        if not self._start_time:
            return "--:--"
        end = self._end_time or time.time()
        elapsed = max(1, int(end - self._start_time))
        m, s = divmod(elapsed, 60)
        h, m = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

    def _iou(self, a, b):
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        return inter / (area_a + area_b - inter + 1e-6)

    def _skin_ratio(self, face):
        ycrcb = cv2.cvtColor(face, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
        return skin.mean() / 255

    def _is_low_saturation_face(self, face):
        if face is None or face.size == 0:
            return False
        hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        return float(saturation.mean()) < 18.0

    def _valid_landmarks(self, face):
        if self._stop:
            return False
        if self.mp_face is None:
            return True
        rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        result = self.mp_face.process(rgb)
        if not result.multi_face_landmarks:
            return False
        lm = result.multi_face_landmarks[0].landmark
        left_eye, right_eye, nose, mouth = lm[33], lm[263], lm[1], lm[13]
        if not (left_eye.y < nose.y < mouth.y):
            return False
        if abs(left_eye.x - right_eye.x) < (0.020 if self.profile == "High" else 0.030):
            return False
        return True

    def _face_crop_box(self, box, frame_shape):
        x1, y1, x2, y2 = box
        frame_h, frame_w = frame_shape[:2]
        face_w = max(1, x2 - x1)
        face_h = max(1, y2 - y1)
        crop_h = min(frame_h, max(face_h * 1.9, face_w * 1.75))
        crop_w = min(frame_w, max(face_w * 1.7, crop_h * 0.88))
        crop_h = min(frame_h, max(crop_h, crop_w / 0.92))
        eye_x = (x1 + x2) / 2.0
        eye_y = y1 + face_h * 0.38
        crop_x1 = eye_x - crop_w / 2.0
        crop_y1 = eye_y - crop_h * 0.42
        crop_x1 = min(max(0.0, crop_x1), frame_w - crop_w)
        crop_y1 = min(max(0.0, crop_y1), frame_h - crop_h)
        crop_x2 = crop_x1 + crop_w
        crop_y2 = crop_y1 + crop_h
        return (
            int(round(crop_x1)),
            int(round(crop_y1)),
            int(round(crop_x2)),
            int(round(crop_y2)),
        )

    def _bbox_to_measurement(self, box):
        x1, y1, x2, y2 = [float(v) for v in box]
        return np.array([
            [(x1 + x2) / 2.0],
            [(y1 + y2) / 2.0],
            [max(1.0, x2 - x1)],
            [max(1.0, y2 - y1)],
        ], dtype=np.float32)

    def _measurement_to_bbox(self, measurement):
        cx, cy, w, h = [float(v) for v in measurement[:4, 0]]
        half_w = max(1.0, w) / 2.0
        half_h = max(1.0, h) / 2.0
        return (
            int(round(cx - half_w)),
            int(round(cy - half_h)),
            int(round(cx + half_w)),
            int(round(cy + half_h)),
        )

    def _new_sort_state(self, box):
        state = np.zeros((8, 1), dtype=np.float32)
        state[:4] = self._bbox_to_measurement(box)
        covariance = np.eye(8, dtype=np.float32)
        covariance[:4, :4] *= 10.0
        covariance[4:, 4:] *= 1000.0
        return state, covariance

    def _sort_predict(self, track):
        transition = np.eye(8, dtype=np.float32)
        for i in range(4):
            transition[i, i + 4] = 1.0
        process_noise = np.eye(8, dtype=np.float32) * 0.03
        process_noise[4:, 4:] *= 8.0
        track["state"] = transition @ track["state"]
        track["covariance"] = transition @ track["covariance"] @ transition.T + process_noise
        track["box"] = self._measurement_to_bbox(track["state"])

    def _sort_update(self, track, box):
        measurement = self._bbox_to_measurement(box)
        observation = np.zeros((4, 8), dtype=np.float32)
        observation[:4, :4] = np.eye(4, dtype=np.float32)
        noise = np.eye(4, dtype=np.float32) * 8.0
        innovation = measurement - observation @ track["state"]
        residual_cov = observation @ track["covariance"] @ observation.T + noise
        try:
            gain = track["covariance"] @ observation.T @ np.linalg.inv(residual_cov)
        except np.linalg.LinAlgError:
            gain = track["covariance"] @ observation.T @ np.linalg.pinv(residual_cov)
        track["state"] = track["state"] + gain @ innovation
        identity = np.eye(8, dtype=np.float32)
        track["covariance"] = (identity - gain @ observation) @ track["covariance"]
        track["box"] = self._measurement_to_bbox(track["state"])

    def _match_face_detections(self, tracks, detections, threshold=0.25):
        pairs = []
        for track_idx, track in enumerate(tracks):
            for det_idx, detection in enumerate(detections):
                overlap = self._iou(track["box"], detection["box"])
                appearance = None
                left = track.get("appearance_feature")
                right = detection.get("appearance_feature")
                if self.appearance_tracking and left is not None and right is not None:
                    try:
                        appearance = float(np.clip(
                            np.dot(np.asarray(left).reshape(-1),
                                   np.asarray(right).reshape(-1)), -1.0, 1.0))
                    except Exception:
                        appearance = None
                # A aparencia ajuda quando os rostos se cruzam.
                eligible = overlap >= threshold
                if (eligible and self.identity_mode and appearance is not None
                        and appearance < .05):
                    eligible = False
                if not eligible and appearance is not None:
                    eligible = overlap >= 0.08 and appearance >= 0.58
                if eligible:
                    score = overlap
                    if appearance is not None:
                        appearance_weight = .38 if self.identity_mode else .18
                        score = (overlap * (1.0 - appearance_weight) +
                                 max(0.0, appearance) * appearance_weight)
                        if overlap < threshold:
                            score -= 0.08
                    pairs.append((score, track_idx, det_idx))
        pairs.sort(reverse=True)
        matched_tracks = set()
        matched_detections = set()
        matches = []
        for _score, track_idx, det_idx in pairs:
            if track_idx in matched_tracks or det_idx in matched_detections:
                continue
            matched_tracks.add(track_idx)
            matched_detections.add(det_idx)
            matches.append((track_idx, det_idx))
        unmatched_tracks = [i for i in range(len(tracks)) if i not in matched_tracks]
        unmatched_detections = [i for i in range(len(detections)) if i not in matched_detections]
        return matches, unmatched_tracks, unmatched_detections

    def _face_quality_score(self, box, frame_shape, confidence, sharpness):
        h_frame, w_frame = frame_shape[:2]
        x1, y1, x2, y2 = [float(v) for v in box]
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        area_ratio = min(1.0, (w * h) / max(1.0, float(w_frame * h_frame)) * 80.0)
        sharp_score = min(1.0, max(0.0, float(sharpness) / 160.0))
        conf_score = min(1.0, max(0.0, float(confidence)))

        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        dx = abs(cx - (w_frame / 2.0)) / max(1.0, w_frame / 2.0)
        dy = abs(cy - (h_frame / 2.0)) / max(1.0, h_frame / 2.0)
        center_score = max(0.0, 1.0 - min(1.0, (dx * dx + dy * dy) ** 0.5))

        return (
            sharp_score * 0.42 +
            conf_score * 0.30 +
            area_ratio * 0.18 +
            center_score * 0.10
        )

    def _track_valid_ratio(self, track):
        return track.get("valid", 0) / max(track.get("frames", 0), 1)

    def _track_passes_face_gate(self, track, cfg):
        if track.get("face") is None:
            return False

        valid_ratio = self._track_valid_ratio(track)
        sharpness = float(track.get("score", 0.0))
        quality = float(track.get("quality", 0.0))
        confidence = float(track.get("confidence", 0.0))
        face_aspect = float(track.get("face_aspect", 1.0))
        touches_top = bool(track.get("touches_top", False))

        if self.profile == "High" and self.mp_face is not None:
            strong_landmarks = (
                valid_ratio >= 0.75 and
                sharpness >= cfg["min_sharpness"]
            )
            partial_landmarks = (
                valid_ratio >= 0.25 and
                confidence >= 0.70 and
                quality >= 0.72 and
                sharpness >= 20.0
            )
            rotated_face = (
                valid_ratio == 0.0 and
                confidence >= 0.70 and
                quality >= 0.78 and
                sharpness >= 100.0
            )
            side_profile = (
                track.get("frames", 0) >= 6 and
                track.get("valid", 0) >= 2 and
                valid_ratio >= 0.12 and
                confidence >= 0.76 and
                0.50 <= face_aspect <= 0.82
            )
            close_face = (
                track.get("frames", 0) >= 12 and
                confidence >= 0.79 and
                quality >= 0.50 and
                sharpness >= 20.0 and
                touches_top and
                0.75 <= face_aspect <= 1.45
            )
            return strong_landmarks or partial_landmarks or rotated_face or side_profile or close_face

        landmark_pass = (
            valid_ratio >= cfg["min_valid_ratio"] and
            sharpness >= cfg["min_sharpness"]
        )
        detector_pass = (
            self.mp_face is None and
            confidence >= cfg["strong_conf"] and
            quality >= cfg["min_quality"] and
            sharpness >= cfg["min_sharpness"]
        )
        permissive_high_pass = (
            self.mp_face is None and
            self.profile == "High" and
            confidence >= cfg["strong_conf"] and
            quality >= cfg["min_quality"] and
            sharpness >= max(1.0, cfg["min_sharpness"] * 0.5)
        )
        return landmark_pass or detector_pass or permissive_high_pass

    def _create_face_track(self, track_id, detection, ttl_frames, frame_idx, fps):
        state, covariance = self._new_sort_state(detection["box"])
        timestamp = self._frame_time(frame_idx, fps)
        valid = 1 if detection.get("landmarks_valid") else 0
        candidate = {
            "frame": int(frame_idx),
            "box": list(detection["box"]),
            "crop_box": list(detection["crop_box"]),
        }
        return {
            "id": track_id,
            "box": detection["box"],
            "best_box": tuple(int(value) for value in detection["box"]),
            "best_crop_box": tuple(int(value) for value in detection["crop_box"]),
            "state": state,
            "covariance": covariance,
            "ttl": ttl_frames,
            "frames": 1,
            "valid": valid,
            "score": detection["sharp"],
            "quality": detection["quality"],
            "confidence": detection["confidence"],
            "face_aspect": detection["face_aspect"],
            "touches_top": detection["touches_top"],
            "face": detection["face_crop"].copy(),
            "first_seen": timestamp,
            "last_seen": timestamp,
            "best_time": timestamp,
            "first_frame": int(frame_idx),
            "last_frame": int(frame_idx),
            "best_frame": int(frame_idx),
            "recent_candidates": [candidate],
            "review_candidates": [candidate],
            "identity_samples": ([
                (float(detection["quality"]),
                 detection["identity_face"].copy(),
                 detection["face_crop"].copy(),
                 tuple(detection["box"]), tuple(detection["crop_box"]),
                 timestamp, int(frame_idx))
            ] if self.identity_mode else []),
            "appearance_feature": detection.get("appearance_feature"),
        }

    def _update_face_track(self, track, detection, ttl_frames, min_lm_frames, frame_idx, fps):
        timestamp = self._frame_time(frame_idx, fps)
        self._sort_update(track, detection["box"])
        candidate = {
            "frame": int(frame_idx),
            "box": list(detection["box"]),
            "crop_box": list(detection["crop_box"]),
        }
        recent = track.setdefault("recent_candidates", [])
        recent.append(candidate)
        del recent[:-16]
        track["ttl"] = ttl_frames
        track["frames"] += 1
        track["last_seen"] = timestamp
        track["last_frame"] = int(frame_idx)
        track["confidence"] = max(track.get("confidence", 0.0), detection["confidence"])
        if detection["quality"] > track.get("quality", 0.0):
            track["score"] = detection["sharp"]
            track["quality"] = detection["quality"]
            track["face_aspect"] = detection["face_aspect"]
            track["touches_top"] = detection["touches_top"]
            track["face"] = detection["face_crop"].copy()
            track["best_box"] = tuple(int(value) for value in detection["box"])
            track["best_crop_box"] = tuple(int(value) for value in detection["crop_box"])
            track["best_time"] = timestamp
            track["best_frame"] = int(frame_idx)
            track["review_candidates"] = list(recent)
            if detection.get("appearance_feature") is not None:
                track["appearance_feature"] = detection["appearance_feature"]
        elif len(track.setdefault("review_candidates", [])) < 31:
            track["review_candidates"].append(candidate)
        if detection.get("landmarks_valid") or (
                track["frames"] >= min_lm_frames and self._valid_landmarks(detection["face_raw"])):
            track["valid"] = min(track["valid"] + 1, track["frames"])
        if self.identity_mode:
            samples = track.setdefault("identity_samples", [])
            samples.append((float(detection["quality"]),
                            detection["identity_face"].copy(),
                            detection["face_crop"].copy(),
                            tuple(detection["box"]),
                            tuple(detection["crop_box"]),
                            timestamp, int(frame_idx)))
            samples.sort(key=lambda item: item[0], reverse=True)
            del samples[5:]

    def _save_face_track_if_valid(self, track, outdir, min_required, cfg):
        has_enough_frames = track["frames"] >= min_required
        passes_gate = self._track_passes_face_gate(track, cfg)
        accepted = bool(has_enough_frames and passes_gate and track.get("face") is not None)
        identity_match = self._identity_match(track) if self.identity_mode else None
        if self.identity_mode:
            accepted = bool(accepted and identity_match is not None)
        if accepted:
            if identity_match is not None and len(identity_match) >= 3:
                sample_index = int(identity_match[2])
                samples = track.get("identity_samples", [])
                if 0 <= sample_index < len(samples) and len(samples[sample_index]) >= 3:
                    matched_sample = samples[sample_index]
                    matched_face = matched_sample[2]
                    if matched_face is not None and matched_face.size:
                        track["face"] = matched_face.copy()
                        if len(matched_sample) >= 7:
                            track["best_box"] = tuple(matched_sample[3])
                            track["best_crop_box"] = tuple(matched_sample[4])
                            track["best_time"] = float(matched_sample[5])
                            track["best_frame"] = int(matched_sample[6])
            fname = f"face_{self.done + 1}.png"
            path = os.path.join(outdir, fname)
            if cv2.imwrite(path, track["face"]):
                self.done += 1
                metadata = self._face_metadata(track, fname)
                metadata.update(accepted=True, rejection_reason="")
                if identity_match is not None:
                    metadata.update(
                        identity_similarity=round(identity_match[0], 6),
                        identity_query=identity_match[1])
                self._saved_faces.append(metadata)
                self._face_candidates.append(metadata)
                self._publish_face_candidate(metadata)
                return
        if not self.keep_rejected or self.identity_mode:
            return
        reason = ("Insufficient duration" if not has_enough_frames else
                  "Automatic quality filter" if not passes_gate else
                  "Crop could not be saved")
        fname = f"candidate_{int(track.get('id', 0))}.png"
        face = track.get("face")
        saved = bool(face is not None and cv2.imwrite(
            os.path.join(outdir, fname), face,
            [int(cv2.IMWRITE_PNG_COMPRESSION), 1]))
        metadata = self._face_metadata(track, fname if saved else "")
        metadata.update(accepted=False, rejection_reason=reason)
        self._face_candidates.append(metadata)
        self._publish_face_candidate(metadata)

    def run(self):
        if self._stop:
            return False
        self._load_deps()
        if self._stop:
            if self.mp_face:
                try:
                    self.mp_face.close()
                except Exception:
                    pass
            self.mp_face = None
            self.model = None
            self.face_recognizer = None
            self.torch = None
            self.device = None
            return False

        self._start_time = time.time()
        cap = cv2.VideoCapture(self.video)
        self._cap = cap
        prefetcher = None
        try:
            if self.progress and self._ui_alive:
                self.progress.after(0, lambda: self.progress.set_status("Detecting faces"))
            fps, total_frames = self._get_video_timing(cap)

            tracks = []
            outdir = build_output_dir(self.output, mode="faces",
                                      profile=self.profile, accel=self.accel)
            self._output_dir = outdir
            frame_idx = 0
            inferred_frames = 0
            decode_seconds = 0.0
            inference_seconds = 0.0
            track_id = 0
            min_lm_frames = 1 if self.profile == "High" else 2
            iou_thresh = 0.45
            sample_keep, sample_cycle = {
                "High": (1, 1),
                "Normal": (2, 3),
                "Low": (1, 2),
            }.get(self.profile, (2, 3))
            effective_fps = fps * (sample_keep / sample_cycle)
            ttl_frames = max(2, int(round(effective_fps * self.profile_cfg["ttl"])))
            min_required_frames = 3
            if self.device != "cpu":
                prefetcher = _FramePrefetcher(
                    cap, stop_cb=lambda: self._stop, capacity=2)

            while cap.isOpened():
                if self._stop:
                    break
                if prefetcher is not None:
                    ret, frame = prefetcher.read()
                else:
                    decode_started = time.perf_counter()
                    ret, frame = cap.read()
                    decode_seconds += time.perf_counter() - decode_started
                if not ret:
                    break

                frame_idx += 1
                if frame_idx - 1 in self.reset_frames and tracks:
                    cfg = self.profile_cfg
                    min_required = max(
                        min_required_frames, int(effective_fps * cfg["min_frames"]))
                    for track in tracks:
                        self._save_face_track_if_valid(
                            track, outdir, min_required, cfg)
                    tracks = []
                should_infer = ((frame_idx - 1) % sample_cycle) < sample_keep
                if not should_infer:
                    if (self.previewer and self.preview_enabled and
                            getattr(self.previewer, "enabled", True)):
                        now = time.time()
                        if now - self.last_preview >= PREVIEW_INTERVAL:
                            draw = frame.copy()
                            for t in tracks:
                                x1, y1, x2, y2 = t["box"]
                                draw_face_marker(draw, (x1, y1, x2, y2))
                            img = resize_for_preview(
                                Image.fromarray(cv2.cvtColor(draw, cv2.COLOR_BGR2RGB)))
                            if img and self._ui_alive:
                                preview_time = self._frame_time(max(0, frame_idx - 1), fps)
                                self.previewer.after(
                                    0, lambda img=img, seconds=preview_time: (
                                        (self.previewer.update_image_at(img, seconds)
                                         if hasattr(self.previewer, "update_image_at") else
                                         self.previewer.update_image(img))
                                        if self._ui_alive else None))
                            self.last_preview = now

                    if self.log:
                        now = time.time()
                        if now - getattr(self, "_last_eta_update", 0) >= 0.5:
                            self._last_eta_update = now
                            detected_val = self.detected
                            done_val = self.done
                            eta_val = self._calculate_eta(frame_idx, total_frames)
                            self.log.after(0, lambda d=detected_val, c=done_val, e=eta_val:
                            self.log.write_status(detected=d, cut=c, eta=e))

                    if self.progress:
                        ratio = min(1.0, max(self._face_ratio, frame_idx / total_frames))
                        self._face_ratio = ratio
                        if self._ui_alive:
                            self.progress.after(0, lambda v=ratio: self.progress.update(v))
                    continue

                use_cuda = self.device.startswith("cuda")
                inference_started = time.perf_counter()
                results = self.model.predict(
                    frame, conf=self.profile_cfg["conf"], iou=iou_thresh,
                    imgsz=640 if frame.shape[1] <= 1280 else 800,
                    device=self.device, half=use_cuda, verbose=False)[0]
                inference_seconds += time.perf_counter() - inference_started
                inferred_frames += 1

                detections = []
                boxes_xyxy = results.boxes.xyxy
                boxes_conf = getattr(results.boxes, "conf", None)
                boxes_keypoints = (results.keypoints.xy if
                                   results.keypoints is not None else None)
                for box_index, box in enumerate(boxes_xyxy):
                    box = box.squeeze()
                    x1, y1, x2, y2 = map(int, box.tolist())
                    confidence = 1.0
                    if boxes_conf is not None:
                        try:
                            confidence = float(boxes_conf[box_index].item())
                        except Exception:
                            confidence = float(boxes_conf[box_index])
                    face_raw = frame[y1:y2, x1:x2]
                    w, h = x2 - x1, y2 - y1
                    if w < self.profile_cfg["min_size"] or h < self.profile_cfg["min_size"]:
                        continue
                    aspect = w / h
                    min_aspect, max_aspect = (0.50, 1.70) if self.profile == "High" else (0.55, 1.55)
                    if not (min_aspect <= aspect <= max_aspect):
                        continue

                    cx1, cy1, cx2, cy2 = self._face_crop_box(
                        (x1, y1, x2, y2), frame.shape)
                    face_crop = frame[cy1:cy2, cx1:cx2]
                    if face_raw.size == 0:
                        continue
                    skin_ratio = self._skin_ratio(face_raw)
                    skin_min = {"Low": 0.12, "Normal": 0.04, "High": 0.0}.get(self.profile, 0.04)
                    if skin_min > 0.0 and self._is_low_saturation_face(face_raw):
                        skin_min = 0.0
                    if skin_ratio < skin_min:
                        continue

                    fh, fw = face_raw.shape[:2]
                    center_face = face_raw[int(fh * 0.25):int(fh * 0.75),
                    int(fw * 0.25):int(fw * 0.75)]
                    if center_face.size == 0:
                        center_face = face_raw
                    sharp = cv2.Laplacian(center_face, cv2.CV_64F).var()
                    quality = self._face_quality_score(
                        (x1, y1, x2, y2), frame.shape, confidence, sharp)
                    landmarks_valid = self._valid_landmarks(face_raw)
                    identity_points = ([] if boxes_keypoints is None else
                                       boxes_keypoints[box_index].detach().cpu().numpy())
                    identity_face = self._aligned_identity_face(
                        frame, (x1, y1, x2, y2), identity_points,
                        confidence) if (self.identity_mode or self.appearance_tracking) else face_raw
                    appearance_feature = (
                        self._identity_feature(identity_face)
                        if self.appearance_tracking else None)
                    detections.append({
                        "box": (x1, y1, x2, y2),
                        "crop_box": (cx1, cy1, cx2, cy2),
                        "face_raw": face_raw,
                        "face_crop": face_crop,
                        "sharp": sharp,
                        "quality": quality,
                        "confidence": confidence,
                        "face_aspect": aspect,
                        "touches_top": y1 <= max(2, int(frame.shape[0] * 0.03)),
                        "landmarks_valid": landmarks_valid,
                        "identity_face": identity_face,
                        "appearance_feature": appearance_feature,
                    })

                for t in tracks:
                    self._sort_predict(t)

                matches, unmatched_tracks, unmatched_detections = self._match_face_detections(
                    tracks, detections)
                for track_idx, det_idx in matches:
                    self._update_face_track(
                        tracks[track_idx], detections[det_idx], ttl_frames,
                        min_lm_frames, frame_idx, fps)

                cfg = self.profile_cfg
                min_required = max(min_required_frames, int(effective_fps * cfg["min_frames"]))
                active_tracks = []
                for track_idx in unmatched_tracks:
                    track = tracks[track_idx]
                    track["ttl"] -= 1
                    if track["ttl"] <= 0:
                        self._save_face_track_if_valid(track, outdir, min_required, cfg)
                    else:
                        active_tracks.append(track)

                active_tracks.extend(tracks[track_idx] for track_idx, _det_idx in matches)
                for det_idx in unmatched_detections:
                    track_id += 1
                    self.detected += 1
                    active_tracks.append(
                        self._create_face_track(
                            track_id, detections[det_idx], ttl_frames, frame_idx, fps))

                tracks = active_tracks

                if (self.previewer and self.preview_enabled and
                        getattr(self.previewer, "enabled", True)):
                    now = time.time()
                    if now - self.last_preview >= PREVIEW_INTERVAL:
                        draw = frame.copy()
                        for t in tracks:
                            x1, y1, x2, y2 = t["box"]
                            draw_face_marker(draw, (x1, y1, x2, y2))
                        img = resize_for_preview(
                            Image.fromarray(cv2.cvtColor(draw, cv2.COLOR_BGR2RGB)))
                        if img and self._ui_alive:
                            preview_time = self._frame_time(max(0, frame_idx - 1), fps)
                            self.previewer.after(
                                0, lambda img=img, seconds=preview_time: (
                                    (self.previewer.update_image_at(img, seconds)
                                     if hasattr(self.previewer, "update_image_at") else
                                     self.previewer.update_image(img))
                                    if self._ui_alive else None))
                        self.last_preview = now


                if self.log:
                    now = time.time()
                    if now - getattr(self, "_last_eta_update", 0) >= 0.5:
                        self._last_eta_update = now
                        detected_val = self.detected
                        done_val = self.done
                        eta_val = self._calculate_eta(frame_idx, total_frames)
                        self.log.after(0, lambda d=detected_val, c=done_val, e=eta_val:
                        self.log.write_status(detected=d, cut=c, eta=e))


                if self.progress:
                    ratio = min(1.0, max(self._face_ratio, frame_idx / total_frames))
                    self._face_ratio = ratio
                    progress_ratio = ratio
                    if self._ui_alive:
                        self.progress.after(0, lambda v=progress_ratio: self.progress.update(v))

            cfg = self.profile_cfg
            min_required = max(min_required_frames, int(effective_fps * cfg["min_frames"]))
            for t in tracks:
                self._save_face_track_if_valid(t, outdir, min_required, cfg)
            if self.log and self._ui_alive and not self._stop:
                self.log.after(0, lambda d=self.detected, c=self.done:
                self.log.write_status(detected=d, cut=c, eta="00:00"))
        finally:
            if prefetcher is not None:
                prefetcher.close()
                decode_seconds = prefetcher.decode_seconds
            if cap:
                try:
                    cap.release()
                except Exception:
                    pass
            self._cap = None
            if self.torch is not None:
                try:
                    if self.torch.cuda.is_available():
                        self.torch.cuda.empty_cache()
                    elif (self.device == "mps" and
                          hasattr(self.torch, "mps") and
                          hasattr(self.torch.mps, "empty_cache")):
                        self.torch.mps.empty_cache()
                except Exception:
                    pass
            self.model = None
            self.face_recognizer = None
            if self.mp_face:
                try:
                    self.mp_face.close()
                except Exception:
                    pass
            self.mp_face = None
            self.torch = None
            self.device = None

        self._end_time = time.time()
        total_seconds = max(0.0, self._end_time - self._start_time)
        self._stage_timings.update({
            "decode_seconds": round(decode_seconds, 6),
            "inference_seconds": round(inference_seconds, 6),
            "postprocess_and_ui_seconds": round(max(
                0.0, total_seconds - decode_seconds - inference_seconds), 6),
            "inferred_frames": int(inferred_frames),
            "decode_prefetch": prefetcher is not None,
            "processing_seconds": round(total_seconds, 6),
        })
        self._stage_timings["measured_pipeline_seconds"] = round(
            total_seconds + float(
                self._stage_timings.get("analysis_proxy_seconds", 0.0) or 0.0),
            6)
        self._write_face_metadata(outdir, fps, frame_idx)
        return not self._stop

    def _frame_time(self, frame_idx, fps):
        return max(0.0, float(frame_idx) / max(float(fps or 0.0), 1.0))

    def _format_video_time(self, seconds):
        seconds = max(0.0, float(seconds or 0.0))
        total_ms = int(round(seconds * 1000.0))
        ms = total_ms % 1000
        total_seconds = total_ms // 1000
        s = total_seconds % 60
        total_minutes = total_seconds // 60
        m = total_minutes % 60
        h = total_minutes // 60
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

    def _format_process_timestamp(self, ts):
        if not ts:
            return None
        try:
            return datetime.datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")
        except Exception:
            return None

    def _format_elapsed(self, seconds):
        seconds = max(0, int(round(float(seconds or 0))))
        m, s = divmod(seconds, 60)
        h, m = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

    def _face_metadata(self, track, filename):
        first_seen = float(track.get("first_seen", 0.0))
        last_seen = float(track.get("last_seen", first_seen))
        best_time = float(track.get("best_time", first_seen))
        frames_seen = int(track.get("frames", 0))
        valid_frames = int(track.get("valid", 0))
        candidates_by_frame = {
            int(candidate["frame"]): candidate
            for candidate in track.get("review_candidates", [])
            if candidate.get("frame") is not None
        }
        candidates = [candidates_by_frame[frame] for frame in sorted(candidates_by_frame)]
        return {
            "track_id": int(track.get("id", 0)),
            "file": filename,
            "first_seen": self._format_video_time(first_seen),
            "last_seen": self._format_video_time(last_seen),
            "duration": round(max(0.0, last_seen - first_seen), 3),
            "best_frame_time": self._format_video_time(best_time),
            "first_frame": int(track.get("first_frame", 0)),
            "last_frame": int(track.get("last_frame", 0)),
            "best_frame": int(track.get("best_frame", 0)),
            "box": list(track.get("best_box") or track.get("box") or ()),
            "crop_box": list(track.get("best_crop_box") or ()),
            "review_frames": candidates[:31],
            "frames_seen": frames_seen,
            "valid_landmark_frames": valid_frames,
            "valid_landmark_ratio": round(valid_frames / max(frames_seen, 1), 4),
            "confidence": round(float(track.get("confidence", 0.0)), 4),
            "quality": round(float(track.get("quality", 0.0)), 4),
            "sharpness": round(float(track.get("score", 0.0)), 4),
        }

    def _write_face_metadata(self, outdir, fps, frames_processed):
        try:
            end_time = self._end_time or time.time()
            elapsed = max(0.0, end_time - self._start_time) if self._start_time else 0.0
            face_records = []
            for face in self._saved_faces:
                record = dict(face)
                path = os.path.join(outdir, record.get("file", ""))
                image = cv2.imread(path) if os.path.isfile(path) else None
                record["file_size_bytes"] = (
                    os.path.getsize(path) if os.path.isfile(path) else None)
                record["image_width"] = (
                    int(image.shape[1]) if image is not None else None)
                record["image_height"] = (
                    int(image.shape[0]) if image is not None else None)
                face_records.append(record)
            saved_files = [face.get("file", "") for face in face_records]
            files_present = all(
                filename and os.path.isfile(os.path.join(outdir, filename))
                for filename in saved_files)
            unique_names = len(set(saved_files)) == len(saved_files)
            valid_frames = all(
                int(face.get("first_frame", -1)) >= 0 and
                int(face.get("first_frame", -1)) <= int(face.get("best_frame", -1)) <=
                int(face.get("last_frame", -1))
                for face in face_records)
            valid_boxes = all(
                len(face.get("box") or ()) == 4 and
                len(face.get("crop_box") or ()) == 4
                for face in face_records)
            dimensions_match = all(
                face["image_width"] ==
                int(face["crop_box"][2]) - int(face["crop_box"][0]) and
                face["image_height"] ==
                int(face["crop_box"][3]) - int(face["crop_box"][1])
                for face in face_records if len(face.get("crop_box") or ()) == 4)
            issues = []
            if not files_present:
                issues.append("One or more saved face files are missing")
            if not unique_names:
                issues.append("Duplicate face filenames were generated")
            if not valid_frames:
                issues.append("One or more face frame ranges are invalid")
            if not valid_boxes:
                issues.append("One or more saved faces have invalid crop coordinates")
            if not dimensions_match:
                issues.append("One or more saved images do not match their crop dimensions")
            status = "stopped" if self._stop else "completed"
            audit_passed = not issues and not self._stop
            metadata = {
                "summary": {
                    "status": status,
                    "mode": "faces",
                    "faces_detected": int(self.detected),
                    "faces_saved": int(self.done),
                    "tracks_rejected": max(
                        0, len(self._face_candidates) - len(self._saved_faces)),
                    "frames_processed": int(frames_processed),
                    "duration_processed": round(
                        self._frame_time(frames_processed, fps), 4),
                    "audit_passed": audit_passed,
                    "issues": issues,
                },
                "faces": face_records,
                "audit": {
                    "saved_files_present": files_present,
                    "filenames_unique": unique_names,
                    "frame_ranges_valid": valid_frames,
                    "crop_coordinates_valid": valid_boxes,
                    "saved_dimensions_match_crop": dimensions_match,
                    "identity_note": (
                        "track_id groups one continuous face track; it does not identify a person globally."
                    ),
                },
                "video": {
                    "file": os.path.basename(self.video),
                    "path": self.video,
                    "fps": round(float(fps or 0.0), 6),
                    "frames_processed": int(frames_processed),
                    "duration_processed": round(self._frame_time(frames_processed, fps), 4),
                },
                "process": {
                    "mode": "faces",
                    "profile": self.profile,
                    "accel": self.accel,
                    "acceleration_requested": self.requested_accel,
                    "acceleration_used": self.accel,
                    "acceleration_fallback": self.requested_accel != self.accel,
                    "acceleration_fallback_reason": self.acceleration_fallback_reason,
                    "started_at": self._format_process_timestamp(self._start_time),
                    "finished_at": self._format_process_timestamp(end_time),
                    "elapsed": self._format_elapsed(elapsed),
                    "elapsed_seconds": round(elapsed, 2),
                    "timings": dict(self._stage_timings),
                },
                "output": {
                    "folder": outdir,
                },
                "results": {
                    "status": status,
                    "faces_detected": int(self.detected),
                    "faces_saved": int(self.done),
                    "tracks_saved": len(self._saved_faces),
                    "tracks_rejected": max(
                        0, len(self._face_candidates) - len(self._saved_faces)),
                    "identity_note": (
                        "track_id groups continuous face tracks only; it is not a global person identity."
                    ),
                },
            }
            if self.keep_rejected:
                metadata["candidates"] = self._face_candidates
            with open(os.path.join(outdir, "faces.json"), "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)
        except Exception as e:
            if DEBUG:
                print(f"[DEBUG] Failed to write face metadata: {e}")

    def _get_video_timing(self, cap):
        fps = self._probe_fps()
        if not fps:
            try:
                fps_raw = cap.get(cv2.CAP_PROP_FPS)
                fps = float(fps_raw) if fps_raw and fps_raw > 0 else None
            except Exception:
                fps = None
        fps = fps or 30.0

        total_frames = self._probe_total_frames(fps)
        if not total_frames:
            try:
                total_frames_raw = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                total_frames = int(float(total_frames_raw))
            except Exception:
                total_frames = 0
        return fps, max(1, int(total_frames or 1))

    def _probe_fps(self):
        cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
               "-show_entries", "stream=avg_frame_rate,r_frame_rate",
               "-of", "json", self.video]
        try:
            data = json.loads(check_output_hidden_cancelable(
                cmd, stop_cb=lambda: self._stop).decode(errors="ignore") or "{}")
            stream = (data.get("streams") or [{}])[0]
            return (
                self._parse_frame_rate(stream.get("avg_frame_rate")) or
                self._parse_frame_rate(stream.get("r_frame_rate"))
            )
        except Exception:
            return None

    def _probe_total_frames(self, fps):
        cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
               "-show_entries", "stream=nb_frames:stream_tags=NUMBER_OF_FRAMES,DURATION",
               "-show_entries", "format=duration",
               "-of", "json", self.video]
        try:
            data = json.loads(check_output_hidden_cancelable(
                cmd, stop_cb=lambda: self._stop).decode(errors="ignore") or "{}")
            stream = (data.get("streams") or [{}])[0]
            for value in (stream.get("nb_frames"), (stream.get("tags") or {}).get("NUMBER_OF_FRAMES")):
                count = self._parse_int(value)
                if count:
                    return count
            tag_duration = (stream.get("tags") or {}).get("DURATION")
            seconds = self._parse_duration_seconds(tag_duration)
            if not seconds:
                seconds = self._parse_float((data.get("format") or {}).get("duration"))
            if seconds and fps > 0:
                return int(round(seconds * fps))
        except Exception:
            pass
        return None

    def _parse_frame_rate(self, value):
        try:
            text = str(value or "").strip()
            if not text or text in {"0/0", "N/A"}:
                return None
            if "/" in text:
                num, den = text.split("/", 1)
                den = float(den)
                if den == 0:
                    return None
                fps = float(num) / den
            else:
                fps = float(text)
            return fps if fps > 0 else None
        except Exception:
            return None

    def _parse_int(self, value):
        try:
            text = str(value or "").strip()
            if not text or text == "N/A":
                return None
            parsed = int(float(text))
            return parsed if parsed > 0 else None
        except Exception:
            return None

    def _parse_float(self, value):
        try:
            text = str(value or "").strip()
            if not text or text == "N/A":
                return None
            parsed = float(text)
            return parsed if parsed > 0 else None
        except Exception:
            return None

    def _parse_duration_seconds(self, value):
        try:
            text = str(value or "").strip()
            if not text:
                return None
            if ":" not in text:
                return self._parse_float(text)
            parts = text.split(":")
            if len(parts) != 3:
                return None
            return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
        except Exception:
            return None

    def _calculate_eta(self, frame_idx, total_frames):
        """Calculate ETA for face detection.
            Based on frame processing rate.
        """
        if frame_idx == 0 or total_frames == 0:
            return "--:--"
        elapsed = time.time() - self._start_time
        if elapsed < 1:
            return "--:--"

        rate = frame_idx / elapsed
        remaining = total_frames - frame_idx
        eta_seconds = int(remaining / rate) if rate > 0 else 0

        if eta_seconds < 0 or eta_seconds > 86400:
            return "--:--"

        m, s = divmod(eta_seconds, 60)
        h, m = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
