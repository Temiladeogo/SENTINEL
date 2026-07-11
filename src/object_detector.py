"""YOLOv8 object detection wrapper."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from src.models import Detection


class ObjectDetector:
    def __init__(self, model_path: str = "yolov8n.pt", confidence_threshold: float = 0.5) -> None:
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self._model: Any = None

    def _ensure_model(self) -> None:
        if self._model is None:
            import torch
            from ultralytics import YOLO

            from src.model_weights import ensure_yolo_weights

            # Required for PyTorch 2.6+ compatibility with YOLO weights
            original_load = torch.load
            torch.load = lambda *args, **kwargs: original_load(
                *args, **{**kwargs, "weights_only": False}
            )

            weights = ensure_yolo_weights(self.model_path)
            self._model = YOLO(str(weights))

            # Restore original torch.load
            torch.load = original_load

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self._ensure_model()
        results = self._model(frame, verbose=False)[0]
        detections: list[Detection] = []
        if results.boxes is None:
            return detections

        names = results.names
        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < self.confidence_threshold:
                continue
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    class_id=cls_id,
                    class_name=names.get(cls_id, str(cls_id)),
                    confidence=conf,
                )
            )
        return detections

    def detect_people(self, frame: np.ndarray) -> list[Detection]:
        return [d for d in self.detect(frame) if d.class_name == "person"]