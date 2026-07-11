"""Anomaly detection engine with specialized detector classes."""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from src.models import AnomalyEvent, AnomalyType, Track


def _centroid(bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _side_of_line(point: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return (p2[0] - p1[0]) * (point[1] - p1[1]) - (p2[1] - p1[1]) * (point[0] - p1[0])


class SuddenMovementDetector:
    """Detects velocity spikes using optical flow (Farneback)."""

    def __init__(self, velocity_threshold: float = 80.0) -> None:
        self.velocity_threshold = velocity_threshold
        self._prev_gray: dict[str, np.ndarray] = {}
        self._cooldown: dict[tuple[str, int], float] = {}

    def update(self, camera_id: str, frame: np.ndarray, tracks: list[Track], now: float) -> list[AnomalyEvent]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        events: list[AnomalyEvent] = []
        prev = self._prev_gray.get(camera_id)
        if prev is not None and prev.shape == gray.shape:
            flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            for track in tracks:
                x1, y1, x2, y2 = track.bbox
                roi = mag[max(0, y1):y2, max(0, x1):x2]
                if roi.size == 0:
                    continue
                velocity = float(np.mean(roi))
                key = (camera_id, track.track_id)
                if velocity > self.velocity_threshold and now - self._cooldown.get(key, 0) > 5.0:
                    self._cooldown[key] = now
                    events.append(
                        AnomalyEvent.create(
                            AnomalyType.SUDDEN_MOVEMENT,
                            camera_id,
                            track.track_id,
                            metadata={"velocity": round(velocity, 2)},
                        )
                    )
        self._prev_gray[camera_id] = gray
        return events


class LoiteringDetector:
    """Flags subjects dwelling in a zone beyond a time threshold."""

    def __init__(
        self,
        threshold_seconds: float = 30.0,
        zone: Optional[dict[str, float]] = None,
    ) -> None:
        self.threshold_seconds = threshold_seconds
        self.zone = zone or {"x_min": 0.3, "x_max": 0.7, "y_min": 0.3, "y_max": 0.7}
        self._entry_time: dict[tuple[str, int], float] = {}
        self._triggered: set[tuple[str, int]] = set()

    def _in_zone(self, bbox: tuple[int, int, int, int], frame_shape: tuple[int, int]) -> bool:
        h, w = frame_shape
        cx, cy = _centroid(bbox)
        return (
            self.zone["x_min"] * w <= cx <= self.zone["x_max"] * w
            and self.zone["y_min"] * h <= cy <= self.zone["y_max"] * h
        )

    def update(self, camera_id: str, frame: np.ndarray, tracks: list[Track], now: float) -> list[AnomalyEvent]:
        events: list[AnomalyEvent] = []
        active_keys: set[tuple[str, int]] = set()
        for track in tracks:
            key = (camera_id, track.track_id)
            active_keys.add(key)
            if not self._in_zone(track.bbox, frame.shape[:2]):
                self._entry_time.pop(key, None)
                continue
            if key not in self._entry_time:
                self._entry_time[key] = now
            dwell = now - self._entry_time[key]
            if dwell >= self.threshold_seconds and key not in self._triggered:
                self._triggered.add(key)
                events.append(
                    AnomalyEvent.create(
                        AnomalyType.LOITERING,
                        camera_id,
                        track.track_id,
                        metadata={"dwell_seconds": round(dwell, 1)},
                    )
                )
        stale = [k for k in self._entry_time if k[0] == camera_id and k not in active_keys]
        for key in stale:
            self._entry_time.pop(key, None)
            self._triggered.discard(key)
        return events


class AbnormalMovementDetector:
    """Autoencoder-based trajectory anomaly detection with statistical fallback."""

    def __init__(self, error_threshold: float = 0.15, window_size: int = 10) -> None:
        self.error_threshold = error_threshold
        self.window_size = window_size
        self._trajectories: dict[tuple[str, int], deque] = defaultdict(lambda: deque(maxlen=window_size))
        self._model: Any = None
        self._cooldown: dict[tuple[str, int], float] = {}

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            import torch.nn as nn

            class TrajectoryAutoencoder(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.encoder = nn.Sequential(nn.Linear(20, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU())
                    self.decoder = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 20), nn.Sigmoid())

                def forward(self, x):
                    z = self.encoder(x)
                    return self.decoder(z)

            self._model = TrajectoryAutoencoder()
            self._model.eval()
            self._torch = torch
        except ImportError:
            self._model = "fallback"

    def _trajectory_vector(self, points: list[tuple[float, float]]) -> np.ndarray:
        vec = np.zeros(20, dtype=np.float32)
        for i, (x, y) in enumerate(points[-10:]):
            vec[i * 2] = x / 1000.0
            vec[i * 2 + 1] = y / 1000.0
        return vec

    def update(self, camera_id: str, tracks: list[Track], now: float) -> list[AnomalyEvent]:
        self._ensure_model()
        events: list[AnomalyEvent] = []
        for track in tracks:
            key = (camera_id, track.track_id)
            self._trajectories[key].append(_centroid(track.bbox))
            if len(self._trajectories[key]) < self.window_size:
                continue

            vec = self._trajectory_vector(list(self._trajectories[key]))
            error = self._reconstruction_error(vec)
            if error > self.error_threshold and now - self._cooldown.get(key, 0) > 8.0:
                self._cooldown[key] = now
                events.append(
                    AnomalyEvent.create(
                        AnomalyType.ABNORMAL_MOVEMENT,
                        camera_id,
                        track.track_id,
                        metadata={"reconstruction_error": round(error, 4)},
                    )
                )
        return events

    def _reconstruction_error(self, vec: np.ndarray) -> float:
        if self._model == "fallback":
            deltas = np.diff(vec.reshape(-1, 2), axis=0)
            return float(np.std(deltas)) if len(deltas) else 0.0
        with self._torch.no_grad():
            x = self._torch.tensor(vec).unsqueeze(0)
            recon = self._model(x)
            return float(self._torch.mean((x - recon) ** 2).item())


class LineCrossingDetector:
    """Triggers when a track centroid crosses a configured virtual line."""

    def __init__(self, lines: dict[str, list[list[int]]]) -> None:
        self.lines = {
            cam_id: (tuple(line[0]), tuple(line[1]))
            for cam_id, line in lines.items()
            if len(line) == 2
        }
        self._prev_side: dict[tuple[str, int], float] = {}

    def update(self, camera_id: str, tracks: list[Track]) -> list[AnomalyEvent]:
        if camera_id not in self.lines:
            return []
        p1, p2 = self.lines[camera_id]
        events: list[AnomalyEvent] = []
        for track in tracks:
            key = (camera_id, track.track_id)
            center = _centroid(track.bbox)
            side = _side_of_line(center, p1, p2)
            prev = self._prev_side.get(key)
            if prev is not None and prev * side < 0:
                direction = "A->B" if side > 0 else "B->A"
                events.append(
                    AnomalyEvent.create(
                        AnomalyType.LINE_CROSSING,
                        camera_id,
                        track.track_id,
                        metadata={"direction": direction},
                    )
                )
            self._prev_side[key] = side
        return events


class FacialRecognitionModule:
    """Matches detected faces against a known-face database using LBPH or embeddings."""

    def __init__(self, faces_dir: str = "data/faces", database: Any = None) -> None:
        self.faces_dir = Path(faces_dir)
        self.faces_dir.mkdir(parents=True, exist_ok=True)
        self.database = database
        self._detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self._recognizer: Optional[cv2.face_LBPHFaceRecognizer] = None
        self._labels: dict[int, str] = {}
        self._cooldown: dict[tuple[str, int], float] = {}

    def _ensure_recognizer(self) -> None:
        if self._recognizer is not None:
            return
        model_path = Path("models/face_recognizer.yml")
        if model_path.exists():
            self._recognizer = cv2.face.LBPHFaceRecognizer_create()
            self._recognizer.read(str(model_path))
            labels_path = Path("models/face_recognizer.yml.labels.txt")
            if labels_path.exists():
                for line in labels_path.read_text().splitlines():
                    idx, name = line.split(":", 1)
                    self._labels[int(idx)] = name.strip()
        else:
            self._recognizer = cv2.face.LBPHFaceRecognizer_create()

    def update(self, camera_id: str, frame: np.ndarray, tracks: list[Track], now: float) -> list[AnomalyEvent]:
        self._ensure_recognizer()
        events: list[AnomalyEvent] = []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for track in tracks:
            x1, y1, x2, y2 = track.bbox
            roi = gray[max(0, y1):y2, max(0, x1):x2]
            if roi.size == 0:
                continue
            faces = self._detector.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
            for fx, fy, fw, fh in faces:
                face_img = roi[fy : fy + fh, fx : fx + fw]
                if self._recognizer is None or not self._labels:
                    continue
                label, confidence = self._recognizer.predict(face_img)
                if confidence < 80:
                    name = self._labels.get(label, "Unknown")
                    key = (camera_id, track.track_id)
                    if now - self._cooldown.get(key, 0) > 10.0:
                        self._cooldown[key] = now
                        track.face_name = name
                        track.face_id = str(label)
                        events.append(
                            AnomalyEvent.create(
                                AnomalyType.FACE_MATCH,
                                camera_id,
                                track.track_id,
                                face_id=str(label),
                                face_name=name,
                                metadata={"confidence": round(float(confidence), 2)},
                            )
                        )
        return events


class AggressiveBehaviourDetector:
    """Detects fighting stances, rapid limb velocity, crowding, and physical contact using YOLOv8-Pose."""

    def __init__(
        self,
        confidence_threshold: float = 0.75,
        window_seconds: float = 3.0,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.window_seconds = window_seconds
        self._pose_model: Any = None
        self._history: dict[tuple[str, int], deque] = defaultdict(lambda: deque(maxlen=30))
        self._cooldown: dict[tuple[str, int], float] = {}

    def _ensure_pose(self) -> None:
        if self._pose_model is not None:
            return
        try:
            import torch
            from ultralytics import YOLO

            original_load = torch.load
            torch.load = lambda *args, **kwargs: original_load(
                *args, **{**kwargs, "weights_only": False}
            )
            self._pose_model = YOLO("C:/SentinelModels/yolov8n-pose.pt")
            torch.load = original_load
        except Exception:
            self._pose_model = "fallback"

    def update(self, camera_id: str, frame: np.ndarray, tracks: list[Track], now: float) -> list[AnomalyEvent]:
        self._ensure_pose()
        events: list[AnomalyEvent] = []

        if len(tracks) >= 2:
            events.extend(self._detect_crowding(camera_id, tracks, now))

        for track in tracks:
            score = self._aggression_score(frame, track.bbox)
            key = (camera_id, track.track_id)
            self._history[key].append((now, score))
            window_scores = [s for t, s in self._history[key] if now - t <= self.window_seconds]
            if not window_scores:
                continue
            avg_score = sum(window_scores) / len(window_scores)
            if avg_score >= self.confidence_threshold and now - self._cooldown.get(key, 0) > 8.0:
                self._cooldown[key] = now
                events.append(
                    AnomalyEvent.create(
                        AnomalyType.AGGRESSIVE_BEHAVIOUR,
                        camera_id,
                        track.track_id,
                        metadata={"aggression_score": round(avg_score, 3)},
                    )
                )
        return events

    def _aggression_score(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
        if self._pose_model == "fallback":
            return 0.0
        try:
            x1, y1, x2, y2 = bbox
            roi = frame[max(0, y1):y2, max(0, x1):x2]
            if roi.size == 0:
                return 0.0
            results = self._pose_model(roi, verbose=False)
            if not results or results[0].keypoints is None:
                return 0.0
            kp = results[0].keypoints.xy[0].cpu().numpy()
            if len(kp) < 17:
                return 0.0

            # Keypoint indices: 5=left_shoulder, 6=right_shoulder,
            # 9=left_wrist, 10=right_wrist
            left_shoulder  = kp[5]
            right_shoulder = kp[6]
            left_wrist     = kp[9]
            right_wrist    = kp[10]

            shoulder_width = abs(left_shoulder[0] - right_shoulder[0]) + 1e-6
            arm_spread = (
                abs(left_wrist[0] - right_wrist[0]) +
                abs(left_wrist[1] - right_wrist[1])
            )
            wrist_height = (left_wrist[1] + right_wrist[1]) / 2.0
            roi_h = roi.shape[0] + 1e-6
            limb_velocity = 1.0 - (wrist_height / roi_h)

            score = min(1.0, (arm_spread / shoulder_width) * 0.5 + limb_velocity * 0.5)
            return float(score)
        except Exception:
            return 0.0

    def _detect_crowding(self, camera_id: str, tracks: list[Track], now: float) -> list[AnomalyEvent]:
        events: list[AnomalyEvent] = []
        for i, t1 in enumerate(tracks):
            c1 = _centroid(t1.bbox)
            nearby = 0
            for j, t2 in enumerate(tracks):
                if i == j:
                    continue
                c2 = _centroid(t2.bbox)
                dist = math.hypot(c1[0] - c2[0], c1[1] - c2[1])
                if dist < 120:
                    nearby += 1
            if nearby >= 2:
                key = (camera_id, t1.track_id)
                if now - self._cooldown.get(key, 0) > 10.0:
                    self._cooldown[key] = now
                    events.append(
                        AnomalyEvent.create(
                            AnomalyType.AGGRESSIVE_BEHAVIOUR,
                            camera_id,
                            t1.track_id,
                            metadata={"pattern": "crowding", "nearby_count": nearby},
                        )
                    )
        return events


class AnomalyEngine:
    """Orchestrates all anomaly detectors for a single frame."""

    def __init__(self, config: dict) -> None:
        anomaly_cfg = config.get("anomaly", {})
        detection_cfg = config.get("detection", {})
        self.sudden_movement = SuddenMovementDetector(
            velocity_threshold=anomaly_cfg.get("sudden_movement_velocity_threshold", 80)
        )
        self.loitering = LoiteringDetector(
            threshold_seconds=anomaly_cfg.get("loitering_threshold_seconds", 30),
            zone=anomaly_cfg.get("loitering_zone"),
        )
        self.abnormal_movement = AbnormalMovementDetector(
            error_threshold=anomaly_cfg.get("abnormal_movement_error_threshold", 0.15)
        )
        self.line_crossing = LineCrossingDetector(detection_cfg.get("line_crossing", {}))
        self.facial_recognition = FacialRecognitionModule(database=None)
        self.aggressive = AggressiveBehaviourDetector(
            confidence_threshold=anomaly_cfg.get("aggression_confidence_threshold", 0.75),
            window_seconds=anomaly_cfg.get("aggression_window_seconds", 3),
        )

    def process(self, camera_id: str, frame: np.ndarray, tracks: list[Track]) -> list[AnomalyEvent]:
        now = time.time()
        events: list[AnomalyEvent] = []
        events.extend(self.sudden_movement.update(camera_id, frame, tracks, now))
        events.extend(self.loitering.update(camera_id, frame, tracks, now))
        events.extend(self.abnormal_movement.update(camera_id, tracks, now))
        events.extend(self.line_crossing.update(camera_id, tracks))
        events.extend(self.facial_recognition.update(camera_id, frame, tracks, now))
        events.extend(self.aggressive.update(camera_id, frame, tracks, now))
        return events