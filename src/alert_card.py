"""Individual alert card with clip viewer, acknowledge and track actions."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from src.clip_player import ClipPlayerWidget
from src.gui_styles import (
    ACCENT_RED,
    BG_CARD,
    BORDER,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from src.models import AnomalyEvent, AnomalyStatus


def format_anomaly_id(event: AnomalyEvent) -> str:
    dt = datetime.fromtimestamp(event.timestamp)
    short = event.anomaly_id.replace("-", "")[:4].upper()
    return f"ANO-{dt.strftime('%Y%m%d')}-{short}"


def format_anomaly_type(event: AnomalyEvent) -> str:
    return event.anomaly_type.value.replace("_", " ").upper()


class ClickableThumbnail(QLabel):
    clicked = Signal()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class AlertCardWidget(QWidget):
    """Stacked alert card shown in the alert panel."""

    acknowledged = Signal(str)
    track_requested = Signal(str, str)  # anomaly_id, camera_id
    clip_expanded = Signal(str, bool)

    def __init__(
        self,
        event: AnomalyEvent,
        camera_name: str = "",
        location: str = "",
        is_acknowledged: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.event = event
        self._acknowledged = is_acknowledged
        self._camera_name = camera_name or event.camera_id
        self._location = location or self._camera_name
        self._clip_expanded = False

        border_color = BORDER if is_acknowledged else ACCENT_RED
        self.setStyleSheet(
            f"AlertCardWidget {{ background: {BG_CARD}; border: 1px solid {BORDER}; "
            f"border-left: 4px solid {border_color}; border-radius: 8px; }}"
        )

        self._type_label = QLabel(format_anomaly_type(event))
        self._type_label.setStyleSheet(
            f"color: {ACCENT_RED if not is_acknowledged else TEXT_MUTED}; font-weight: 700; font-size: 14px;"
        )

        ts = datetime.fromtimestamp(event.timestamp)
        time_str = ts.strftime("%H:%M:%S — %a %d %b")
        loc_str = f"📍 {self._camera_name} — {self._location}"
        id_str = f"🆔 {format_anomaly_id(event)}"
        subject = event.face_name or "Unknown"
        if event.face_name and hasattr(event, "face_role"):
            subject = event.face_name
        role = getattr(event, "face_role", None) or (
            event.metadata.get("role", "") if event.metadata else ""
        )
        subject_str = f"👤 {subject}"
        if role:
            subject_str += f" — {role}"

        meta_style = f"color: {TEXT_SECONDARY}; font-size: 12px;"
        self._location_label = QLabel(loc_str)
        self._location_label.setStyleSheet(meta_style)
        self._time_label = QLabel(f"🕐 {time_str}")
        self._time_label.setStyleSheet(meta_style)
        self._id_label = QLabel(id_str)
        self._id_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        self._subject_label = QLabel(subject_str)
        self._subject_label.setStyleSheet(meta_style)

        self._thumb = ClickableThumbnail("🎥 Click to expand clip")
        self._thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._thumb.setMinimumHeight(100)
        self._thumb.setStyleSheet(
            f"background: #0d1117; border: 1px dashed {BORDER}; border-radius: 6px; "
            f"color: {TEXT_MUTED}; font-size: 12px;"
        )
        self._thumb.clicked.connect(self._toggle_clip)

        self._clip_player = ClipPlayerWidget()
        self._clip_player.hide()

        if event.clip_path:
            self._load_thumbnail(event.clip_path)

        self._ack_btn = QPushButton("✅ Acknowledge")
        self._ack_btn.setObjectName("primaryBtn")
        self._ack_btn.clicked.connect(self._on_acknowledge)
        self._track_btn = QPushButton("🔁 Track")
        self._track_btn.clicked.connect(self._on_track)

        if is_acknowledged:
            self._ack_btn.hide()
            self._type_label.setStyleSheet(f"color: {TEXT_MUTED}; font-weight: 600; font-size: 13px;")

        btn_row = QHBoxLayout()
        btn_row.addWidget(self._ack_btn)
        btn_row.addWidget(self._track_btn)
        btn_row.addStretch()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        layout.addWidget(self._type_label)
        layout.addWidget(self._location_label)
        layout.addWidget(self._time_label)
        layout.addWidget(self._id_label)
        layout.addWidget(self._subject_label)
        layout.addWidget(self._thumb)
        layout.addWidget(self._clip_player)
        layout.addLayout(btn_row)

    def _load_thumbnail(self, clip_path: str) -> None:
        cap = cv2.VideoCapture(clip_path)
        ok, frame = cap.read()
        cap.release()
        if ok:
            from src.clip_player import _cv_to_pixmap

            self._thumb.setPixmap(_cv_to_pixmap(frame, 320, 100))
            self._thumb.setText("")
            self._clip_player.load_clip(clip_path)

    def update_clip(self, clip_path: str) -> None:
        self.event.clip_path = clip_path
        self._load_thumbnail(clip_path)

    def _toggle_clip(self) -> None:
        self._clip_expanded = not self._clip_expanded
        if self._clip_expanded:
            self._thumb.hide()
            self._clip_player.show()
            self._clip_player.expand()
            if self.event.clip_path:
                self._clip_player.load_clip(self.event.clip_path)
        else:
            self._clip_player.collapse()
            self._clip_player.hide()
            self._thumb.show()
        self.clip_expanded.emit(self.event.anomaly_id, self._clip_expanded)

    def _on_acknowledge(self) -> None:
        self.event.status = AnomalyStatus.ACKNOWLEDGED
        self._acknowledged = True
        self.setStyleSheet(
            f"AlertCardWidget {{ background: {BG_CARD}; border: 1px solid {BORDER}; "
            f"border-left: 4px solid {BORDER}; border-radius: 8px; }}"
        )
        self._type_label.setStyleSheet(f"color: {TEXT_MUTED}; font-weight: 600; font-size: 13px;")
        self._ack_btn.hide()
        self.acknowledged.emit(self.event.anomaly_id)

    def _on_track(self) -> None:
        self.track_requested.emit(self.event.anomaly_id, self.event.camera_id)

    def set_collapsed(self, collapsed: bool) -> None:
        for w in [
            self._location_label,
            self._time_label,
            self._id_label,
            self._subject_label,
            self._thumb,
            self._clip_player,
            self._track_btn,
        ]:
            w.setVisible(not collapsed)