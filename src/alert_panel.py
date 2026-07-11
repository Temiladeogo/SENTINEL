"""Scrollable alert list with filter bar and active/history sections."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from src.alert_card import AlertCardWidget
from src.gui_styles import BG_SECONDARY, BORDER, TEXT_PRIMARY, TEXT_SECONDARY
from src.models import AnomalyEvent, AnomalyStatus, AnomalyType


class AlertPanelWidget(QWidget):
    """Right-panel alert list with filters, active alerts, and acknowledged history."""

    alert_acknowledged = Signal(str)
    track_camera = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._cards: dict[str, AlertCardWidget] = {}
        self._camera_meta: dict[str, dict] = {}
        self._history_expanded = False

        header = QLabel("🔔 ALERT PANEL")
        header.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-weight: 700; font-size: 15px; padding: 8px 4px;"
        )

        filter_row = QWidget()
        filter_layout = QVBoxLayout(filter_row)
        filter_layout.setContentsMargins(0, 0, 0, 0)

        self._type_filter = QComboBox()
        self._type_filter.addItem("All anomaly types", "")
        for t in AnomalyType:
            self._type_filter.addItem(t.value.replace("_", " ").title(), t.value)
        self._type_filter.currentIndexChanged.connect(self._apply_filters)

        self._camera_filter = QComboBox()
        self._camera_filter.addItem("All cameras", "")
        self._camera_filter.currentIndexChanged.connect(self._apply_filters)

        filter_layout.addWidget(QLabel("Filter by type"))
        filter_layout.addWidget(self._type_filter)
        filter_layout.addWidget(QLabel("Filter by camera"))
        filter_layout.addWidget(self._camera_filter)

        self._active_label = QLabel("Active Alerts")
        self._active_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-weight: 600; padding-top: 8px;")

        self._active_container = QWidget()
        self._active_layout = QVBoxLayout(self._active_container)
        self._active_layout.setContentsMargins(0, 0, 0, 0)
        self._active_layout.setSpacing(8)
        self._active_layout.addStretch()

        self._history_toggle = QPushButton("▼ Acknowledged History")
        self._history_toggle.setStyleSheet(
            f"color: {TEXT_SECONDARY}; border: none; text-align: left; padding: 8px 4px;"
        )
        self._history_toggle.clicked.connect(self._toggle_history)

        self._history_container = QWidget()
        self._history_layout = QVBoxLayout(self._history_container)
        self._history_layout.setContentsMargins(0, 0, 0, 0)
        self._history_layout.setSpacing(8)
        self._history_layout.addStretch()
        self._history_container.hide()

        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(8, 0, 8, 8)
        scroll_layout.addWidget(self._active_label)
        scroll_layout.addWidget(self._active_container)
        scroll_layout.addWidget(self._history_toggle)
        scroll_layout.addWidget(self._history_container)
        scroll_layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(scroll_content)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(header)
        layout.addWidget(filter_row)
        layout.addWidget(scroll, stretch=1)

        self.setStyleSheet(f"background-color: {BG_SECONDARY}; border-left: 1px solid {BORDER};")

    def set_camera_meta(self, cameras: list[dict]) -> None:
        self._camera_meta = {c["camera_id"]: c for c in cameras}
        current = self._camera_filter.currentData()
        self._camera_filter.clear()
        self._camera_filter.addItem("All cameras", "")
        for cam in cameras:
            self._camera_filter.addItem(cam.get("name", cam["camera_id"]), cam["camera_id"])
        if current:
            idx = self._camera_filter.findData(current)
            if idx >= 0:
                self._camera_filter.setCurrentIndex(idx)

    def add_alert(self, event: AnomalyEvent, play_chime: bool = True) -> AlertCardWidget:
        if event.anomaly_id in self._cards:
            card = self._cards[event.anomaly_id]
            if event.clip_path:
                card.update_clip(event.clip_path)
            return card

        meta = self._camera_meta.get(event.camera_id, {})
        card = AlertCardWidget(
            event,
            camera_name=meta.get("name", event.camera_id),
            location=meta.get("location", ""),
            is_acknowledged=event.status in (AnomalyStatus.ACKNOWLEDGED, AnomalyStatus.RESOLVED),
        )
        card.acknowledged.connect(self._on_card_acknowledged)
        card.track_requested.connect(self._on_track_requested)
        self._cards[event.anomaly_id] = card

        if event.status in (AnomalyStatus.ACKNOWLEDGED, AnomalyStatus.RESOLVED):
            self._history_layout.insertWidget(self._history_layout.count() - 1, card)
            card.set_collapsed(True)
        else:
            self._active_layout.insertWidget(0, card)

        self._apply_filters()
        if play_chime:
            self._play_chime()
        return card

    def load_from_db(self, records: list[dict]) -> None:
        for rec in records:
            try:
                anomaly_type = AnomalyType(rec["type"])
            except ValueError:
                continue
            try:
                status = AnomalyStatus(rec["status"])
            except ValueError:
                status = AnomalyStatus.DETECTED
            try:
                event = AnomalyEvent(
                    anomaly_id=rec["anomaly_id"],
                    anomaly_type=anomaly_type,
                    camera_id=rec["camera_id"],
                    track_id=rec.get("track_id"),
                    timestamp=rec["timestamp"],
                    status=status,
                    face_id=rec.get("face_id"),
                    clip_path=rec.get("clip_path"),
                    metadata=rec.get("metadata", {}),
                )
                self.add_alert(event, play_chime=False)
            except Exception as exc:
                print(f"[AlertPanel] Skipping malformed record {rec.get('anomaly_id', '?')}: {exc}")
                continue

    def active_count(self) -> int:
        return sum(
            1
            for c in self._cards.values()
            if c.event.status not in (AnomalyStatus.ACKNOWLEDGED, AnomalyStatus.RESOLVED)
        )

    def last_alert_time(self) -> Optional[datetime]:
        if not self._cards:
            return None
        latest = max(self._cards.values(), key=lambda c: c.event.timestamp)
        return datetime.fromtimestamp(latest.event.timestamp)

    def _on_card_acknowledged(self, anomaly_id: str) -> None:
        card = self._cards.get(anomaly_id)
        if not card:
            return
        self._active_layout.removeWidget(card)
        card.setParent(None)
        card.set_collapsed(True)
        self._history_layout.insertWidget(self._history_layout.count() - 1, card)
        self.alert_acknowledged.emit(anomaly_id)
        self._apply_filters()

    def _on_track_requested(self, anomaly_id: str, camera_id: str) -> None:
        self.track_camera.emit(camera_id)

    def _toggle_history(self) -> None:
        self._history_expanded = not self._history_expanded
        self._history_container.setVisible(self._history_expanded)
        arrow = "▼" if self._history_expanded else "▶"
        self._history_toggle.setText(f"{arrow} Acknowledged History")
        if self._history_expanded:
            for card in self._cards.values():
                if card.event.status in (AnomalyStatus.ACKNOWLEDGED, AnomalyStatus.RESOLVED):
                    card.set_collapsed(False)

    def _apply_filters(self) -> None:
        type_val = self._type_filter.currentData()
        cam_val = self._camera_filter.currentData()
        for card in self._cards.values():
            match_type = not type_val or card.event.anomaly_type.value == type_val
            match_cam = not cam_val or card.event.camera_id == cam_val
            card.setVisible(match_type and match_cam)

    def _play_chime(self) -> None:
        try:
            from PySide6.QtMultimedia import QSoundEffect
            from PySide6.QtCore import QUrl

            if not hasattr(self, "_chime"):
                self._chime = QSoundEffect(self)
            self._chime.setSource(QUrl.fromLocalFile(""))
        except Exception:
            pass

        try:
            import winsound

            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
        except Exception:
            pass