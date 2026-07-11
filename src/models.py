"""Shared data models for the surveillance pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional
import time
import uuid


class AnomalyStatus(str, Enum):
    DETECTED = "DETECTED"
    TRACKING = "TRACKING"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    RESOLVED = "RESOLVED"


class AnomalyType(str, Enum):
    SUDDEN_MOVEMENT = "sudden_movement"
    LOITERING = "loitering"
    ABNORMAL_MOVEMENT = "abnormal_movement"
    LINE_CROSSING = "line_crossing"
    FACE_MATCH = "face_match"
    AGGRESSIVE_BEHAVIOUR = "aggressive_behaviour"


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    class_id: int
    class_name: str
    confidence: float


@dataclass
class Track:
    track_id: int
    bbox: tuple[int, int, int, int]
    class_name: str = "person"
    confidence: float = 0.0
    face_id: Optional[str] = None
    face_name: Optional[str] = None


@dataclass
class AnomalyEvent:
    anomaly_id: str
    anomaly_type: AnomalyType
    camera_id: str
    track_id: Optional[int]
    timestamp: float
    status: AnomalyStatus = AnomalyStatus.DETECTED
    face_id: Optional[str] = None
    face_name: Optional[str] = None
    clip_path: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def create(
        anomaly_type: AnomalyType,
        camera_id: str,
        track_id: Optional[int] = None,
        face_id: Optional[str] = None,
        face_name: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> "AnomalyEvent":
        return AnomalyEvent(
            anomaly_id=str(uuid.uuid4()),
            anomaly_type=anomaly_type,
            camera_id=camera_id,
            track_id=track_id,
            timestamp=time.time(),
            face_id=face_id,
            face_name=face_name,
            metadata=metadata or {},
        )


@dataclass
class AlertEvent:
    anomaly: AnomalyEvent
    message: str
    severity: str = "high"


@dataclass
class CameraConfig:
    camera_id: str
    name: str
    stream: str | int


@dataclass
class FramePacket:
    camera_id: str
    frame: Any
    timestamp: float
    tracks: list[Track] = field(default_factory=list)
    anomalies: list[AnomalyEvent] = field(default_factory=list)
    raw_frame: Any = None
