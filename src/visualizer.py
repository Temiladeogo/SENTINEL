"""Frame annotation utilities."""

from __future__ import annotations

import cv2
import numpy as np

from src.models import AnomalyEvent, AnomalyStatus, Track


# BGR colour language: yellow = normal person, purple = active anomaly
COLOR_NORMAL = (0, 255, 255)       # yellow
COLOR_ANOMALY = (255, 0, 255)      # purple / magenta


def _pulse_thickness(base: int, pulse_phase: float) -> int:
    return max(1, base + int(2 * abs((pulse_phase % 1.0) - 0.5)))


def draw_tracks(
    frame: np.ndarray,
    tracks: list[Track],
    anomalies: list[AnomalyEvent] | None = None,
    pulse_phase: float = 0.0,
    acknowledged_tracks: set[int] | None = None,
) -> np.ndarray:
    output = frame.copy()
    acknowledged_tracks = acknowledged_tracks or set()
    anomaly_by_track: dict[int, AnomalyEvent] = {}
    for anomaly in anomalies or []:
        if anomaly.track_id is not None:
            anomaly_by_track[anomaly.track_id] = anomaly

    for track in tracks:
        x1, y1, x2, y2 = track.bbox
        is_anomaly = track.track_id in anomaly_by_track
        if is_anomaly:
            anomaly = anomaly_by_track[track.track_id]
            is_ack = track.track_id in acknowledged_tracks or anomaly.status == AnomalyStatus.ACKNOWLEDGED
            color = COLOR_ANOMALY
            thickness = 3 if is_ack else _pulse_thickness(2, pulse_phase)
            type_label = anomaly.anomaly_type.value.replace("_", " ").upper()
            label = f"Anomaly #{track.track_id} — {type_label.split()[0]}"
            if not is_ack:
                label = f"⚠ {label}"
        else:
            color = COLOR_NORMAL
            thickness = 2
            label = f"Person #{track.track_id}"
            if track.face_name:
                label += f" | {track.face_name}"

        cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(
            output,
            label,
            (x1, max(y1 - 8, 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
        if is_anomaly:
            tag = anomaly_by_track[track.track_id].anomaly_type.value.replace("_", " ").upper()
            cv2.putText(
                output,
                tag,
                (x1, min(y2 + 18, output.shape[0] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                COLOR_ANOMALY,
                1,
                cv2.LINE_AA,
            )
    return output


def draw_line(frame: np.ndarray, p1: tuple[int, int], p2: tuple[int, int]) -> np.ndarray:
    output = frame.copy()
    cv2.line(output, p1, p2, (255, 255, 0), 2)
    cv2.putText(output, "LINE", p1, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    return output
