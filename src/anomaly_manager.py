"""Anomaly lifecycle management and alert emission."""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Callable, Optional

from src.models import AlertEvent, AnomalyEvent, AnomalyStatus, AnomalyType


class AnomalyManager:
    """Assigns IDs, links metadata, and manages anomaly lifecycle states."""

    def __init__(self) -> None:
        self._active: dict[str, AnomalyEvent] = {}
        self._by_track: dict[tuple[str, int], list[str]] = defaultdict(list)
        self._listeners: list[Callable[[AlertEvent], None]] = []
        self._lock = threading.Lock()

    def on_alert(self, callback: Callable[[AlertEvent], None]) -> None:
        self._listeners.append(callback)

    def _emit(self, event: AnomalyEvent, message: str, severity: str = "high") -> None:
        alert = AlertEvent(anomaly=event, message=message, severity=severity)
        for listener in self._listeners:
            try:
                listener(alert)
            except Exception as exc:
                print(f"[AnomalyManager] Listener failed: {exc}")

    def process(self, events: list[AnomalyEvent]) -> list[AnomalyEvent]:
        accepted: list[AnomalyEvent] = []
        with self._lock:
            for event in events:
                if event.anomaly_id in self._active:
                    continue
                event.status = AnomalyStatus.DETECTED
                self._active[event.anomaly_id] = event
                if event.track_id is not None:
                    self._by_track[(event.camera_id, event.track_id)].append(event.anomaly_id)
                accepted.append(event)
                message = self._format_message(event)
                self._emit(event, message)
        return accepted

    def mark_tracking(self, anomaly_id: str) -> None:
        with self._lock:
            event = self._active.get(anomaly_id)
            if event:
                event.status = AnomalyStatus.TRACKING

    def resolve(self, anomaly_id: str) -> None:
        with self._lock:
            event = self._active.get(anomaly_id)
            if event:
                event.status = AnomalyStatus.RESOLVED

    def attach_clip(self, anomaly_id: str, clip_path: str) -> None:
        with self._lock:
            event = self._active.get(anomaly_id)
            if event:
                event.clip_path = clip_path
                event.status = AnomalyStatus.TRACKING

    def get_active(self) -> list[AnomalyEvent]:
        with self._lock:
            return list(self._active.values())

    @staticmethod
    def _format_message(event: AnomalyEvent) -> str:
        type_label = event.anomaly_type.value.replace("_", " ").title()
        face = f" — {event.face_name}" if event.face_name else ""
        track = f" (Track {event.track_id})" if event.track_id is not None else ""
        return f"[{event.camera_id}] {type_label}{track}{face}"