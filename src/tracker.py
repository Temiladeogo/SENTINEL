"""Multi-object tracker using Deep SORT."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.models import Detection, Track


class MultiObjectTracker:
    def __init__(self, max_age: int = 30) -> None:
        self.max_age = max_age
        self._trackers: dict[str, Any] = {}

    def _get_tracker(self, camera_id: str):
        if camera_id not in self._trackers:
            from deep_sort_realtime.deepsort_tracker import DeepSort

            self._trackers[camera_id] = DeepSort(max_age=self.max_age)
        return self._trackers[camera_id]

    def update(self, camera_id: str, detections: list[Detection], frame: np.ndarray) -> list[Track]:
        tracker = self._get_tracker(camera_id)
        raw = [
            ([d.bbox[0], d.bbox[1], d.bbox[2] - d.bbox[0], d.bbox[3] - d.bbox[1]], d.confidence, d.class_name)
            for d in detections
        ]
        tracks_raw = tracker.update_tracks(raw, frame=frame)
        tracks: list[Track] = []
        for t in tracks_raw:
            if not t.is_confirmed():
                continue
            l, t_y, w, h = map(int, t.to_ltrb())
            tracks.append(
                Track(
                    track_id=int(t.track_id),
                    bbox=(l, t_y, l + w, t_y + h),
                    class_name="person",
                    confidence=float(getattr(t, "det_conf", 0.0) or 0.0),
                )
            )
        return tracks

    def remove_camera(self, camera_id: str) -> None:
        self._trackers.pop(camera_id, None)

    @staticmethod
    def centroid(bbox: tuple[int, int, int, int]) -> tuple[float, float]:
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
