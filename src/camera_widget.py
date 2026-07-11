"""Individual camera tile with live feed rendering, overlays, and interactions."""

from __future__ import annotations

import math
import time
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QMouseEvent, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from src.gui_styles import ACCENT_RED, BG_TERTIARY, BORDER, TEXT_PRIMARY, TEXT_SECONDARY
from src.models import AnomalyEvent, AnomalyStatus, FramePacket, Track
from src.visualizer import draw_tracks


def _cv_to_pixmap(frame: np.ndarray, width: int, height: int) -> QPixmap:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg).scaled(
        width, height, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
    )


class CameraTileWidget(QFrame):
    """Single camera feed tile with header badges, overlays, and click-to-expand."""

    clicked = Signal(str)
    drag_started = Signal(str)

    def __init__(self, camera_id: str, name: str, location: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.camera_id = camera_id
        self.camera_name = name
        self.location = location or name
        self._raw_frame: Optional[np.ndarray] = None
        self._tracks: list[Track] = []
        self._anomalies: list[AnomalyEvent] = []
        self._acknowledged_tracks: set[int] = set()
        self._fps = 0.0
        self._frame_count = 0
        self._fps_timer = time.time()
        self._pulse_phase = 0.0
        self._flash_active = False
        self._drag_pos: Optional[QPoint] = None

        self.setMinimumSize(280, 200)
        self.setObjectName("cameraTile")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._apply_border_style(False)

        self._video = QLabel()
        self._video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._video.setStyleSheet(f"background-color: {BG_TERTIARY}; border: none;")
        self._video.setText(f"{name}\nNo signal")

        self._name_label = QLabel(name)
        self._name_label.setStyleSheet(
            f"background: rgba(0,0,0,0.65); color: {TEXT_PRIMARY}; padding: 3px 8px; "
            "border-radius: 4px; font-weight: 600; font-size: 12px;"
        )
        self._fps_label = QLabel("FPS: --")
        self._fps_label.setStyleSheet(
            f"background: rgba(0,0,0,0.65); color: {TEXT_SECONDARY}; padding: 3px 8px; "
            "border-radius: 4px; font-size: 11px;"
        )

        self._location_badge = QLabel(f"📍 {self.location}")
        self._location_badge.setStyleSheet(
            f"background: rgba(0,0,0,0.65); color: {TEXT_SECONDARY}; padding: 3px 8px; "
            "border-radius: 4px; font-size: 11px;"
        )

        header = QHBoxLayout()
        header.addWidget(self._name_label)
        header.addStretch()
        header.addWidget(self._fps_label)

        overlay_top = QWidget(self)
        overlay_top.setLayout(header)
        overlay_top.setStyleSheet("background: transparent;")
        self._overlay_top = overlay_top

        overlay_bottom = QWidget(self)
        bottom_layout = QHBoxLayout(overlay_bottom)
        bottom_layout.setContentsMargins(4, 0, 4, 4)
        bottom_layout.addWidget(self._location_badge)
        bottom_layout.addStretch()
        overlay_bottom.setStyleSheet("background: transparent;")
        self._overlay_bottom = overlay_bottom

        stack = QVBoxLayout(self)
        stack.setContentsMargins(4, 4, 4, 4)
        stack.addWidget(self._video)

        self._pulse_timer = QTimer(self)
        self._pulse_timer.timeout.connect(self._on_pulse)
        self._pulse_timer.start(50)

        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._end_flash)

    def _apply_border_style(self, anomaly: bool, flash: bool = False) -> None:
        if flash:
            color = ACCENT_RED
            width = 3
        elif anomaly:
            phase = (math.sin(self._pulse_phase * math.pi * 2) + 1) / 2
            # Hex pulse between purple shades (Qt stylesheets reject rgb() here)
            color = "#c084fc" if phase > 0.5 else "#a371f7"
            width = 3
        else:
            color = BORDER
            width = 1
        self.setStyleSheet(
            f"#cameraTile {{ background-color: {BG_TERTIARY}; border: {width}px solid {color}; "
            "border-radius: 8px; }}"
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        margin = 8
        self._overlay_top.setGeometry(margin, margin, self.width() - 2 * margin, 28)
        self._overlay_bottom.setGeometry(margin, self.height() - 32, self.width() - 2 * margin, 28)
        if self._raw_frame is not None:
            self._render_frame()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.position().toPoint()
            self.clicked.emit(self.camera_id)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_pos and (event.position().toPoint() - self._drag_pos).manhattanLength() > 20:
            self.drag_started.emit(self.camera_id)
            self._drag_pos = None
        super().mouseMoveEvent(event)

    def update_packet(
        self,
        packet: FramePacket,
        acknowledged_tracks: Optional[set[int]] = None,
    ) -> None:
        if packet.frame is not None:
           self._raw_frame = (packet.raw_frame if packet.raw_frame is not None else packet.frame).copy()
        self._tracks = packet.tracks
        self._anomalies = packet.anomalies
        if acknowledged_tracks is not None:
            self._acknowledged_tracks = acknowledged_tracks
        self._frame_count += 1
        now = time.time()
        if now - self._fps_timer >= 1.0:
            self._fps = self._frame_count / (now - self._fps_timer)
            self._fps_label.setText(f"FPS: {self._fps:.0f}")
            self._frame_count = 0
            self._fps_timer = now
        has_active_anomaly = any(
            a.status not in (AnomalyStatus.ACKNOWLEDGED, AnomalyStatus.RESOLVED) for a in self._anomalies
        )
        self._apply_border_style(has_active_anomaly)
        self._render_frame()

    def flash(self) -> None:
        self._flash_active = True
        self._apply_border_style(True, flash=True)
        self._flash_timer.start(800)

    def _end_flash(self) -> None:
        self._flash_active = False
        has_active = any(
            a.status not in (AnomalyStatus.ACKNOWLEDGED, AnomalyStatus.RESOLVED) for a in self._anomalies
        )
        self._apply_border_style(has_active)

    def _on_pulse(self) -> None:
        self._pulse_phase = (self._pulse_phase + 0.05) % 1.0
        if not self._flash_active and any(
            a.status not in (AnomalyStatus.ACKNOWLEDGED, AnomalyStatus.RESOLVED) for a in self._anomalies
        ):
            self._apply_border_style(True)
            if self._raw_frame is not None:
                self._render_frame()

    def _render_frame(self) -> None:
        if self._raw_frame is None:
            return
        annotated = draw_tracks(
            self._raw_frame,
            self._tracks,
            self._anomalies,
            pulse_phase=self._pulse_phase,
            acknowledged_tracks=self._acknowledged_tracks,
        )
        w = max(self._video.width(), 280)
        h = max(self._video.height(), 180)
        self._video.setPixmap(_cv_to_pixmap(annotated, w, h))

    def set_location(self, location: str) -> None:
        self.location = location
        self._location_badge.setText(f"📍 {location}")


class CameraGridWidget(QWidget):
    """Responsive camera grid with drag-reorder and fullscreen expand."""

    camera_focus = Signal(str)
    order_changed = Signal(list)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tiles: dict[str, CameraTileWidget] = {}
        self._order: list[str] = []
        self._expanded_id: Optional[str] = None
        self._drag_source: Optional[str] = None
        self._acknowledged_tracks: dict[str, set[int]] = {}

        self._grid_host = QWidget()
        self._grid_layout = QVBoxLayout(self._grid_host)
        self._grid_layout.setContentsMargins(0, 0, 0, 0)

        self._expand_host = QWidget()
        self._expand_layout = QVBoxLayout(self._expand_host)
        self._expand_layout.setContentsMargins(0, 0, 0, 0)
        self._expand_host.hide()

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self._grid_host)
        root.addWidget(self._expand_host)

    def set_cameras(self, cameras: list[dict]) -> None:
        for cam in cameras:
            cid = cam["camera_id"]
            if cid not in self._tiles:
                tile = CameraTileWidget(cid, cam.get("name", cid), cam.get("location", ""))
                tile.clicked.connect(self._on_tile_clicked)
                tile.drag_started.connect(self._on_drag_started)
                self._tiles[cid] = tile
                self._order.append(cid)
                self._acknowledged_tracks[cid] = set()
        self._rebuild_grid()

    def add_camera(self, camera_id: str, name: str, location: str = "") -> None:
        if camera_id in self._tiles:
            return
        tile = CameraTileWidget(camera_id, name, location)
        tile.clicked.connect(self._on_tile_clicked)
        tile.drag_started.connect(self._on_drag_started)
        self._tiles[camera_id] = tile
        self._order.append(camera_id)
        self._acknowledged_tracks[camera_id] = set()
        self._rebuild_grid()

    def update_packet(self, packet: FramePacket) -> None:
        tile = self._tiles.get(packet.camera_id)
        if tile:
            ack = self._acknowledged_tracks.get(packet.camera_id, set())
            tile.update_packet(packet, ack)

    def flash_camera(self, camera_id: str) -> None:
        tile = self._tiles.get(camera_id)
        if tile:
            tile.flash()

    def focus_camera(self, camera_id: str) -> None:
        if camera_id not in self._tiles:
            return
        self._expanded_id = camera_id
        self._show_expanded(camera_id)
        self.camera_focus.emit(camera_id)

    def acknowledge_track(self, camera_id: str, track_id: int) -> None:
        if camera_id in self._acknowledged_tracks:
            self._acknowledged_tracks[camera_id].add(track_id)

    def _on_tile_clicked(self, camera_id: str) -> None:
        if self._expanded_id == camera_id:
            self._expanded_id = None
            self._expand_host.hide()
            self._grid_host.show()
            self._rebuild_grid()
        else:
            self._expanded_id = camera_id
            self._show_expanded(camera_id)

    def _show_expanded(self, camera_id: str) -> None:
        self._grid_host.hide()
        self._expand_host.show()
        while self._expand_layout.count():
            item = self._expand_layout.takeAt(0)
            if item.widget():
                item.widget().setParent(self._expand_host)
        tile = self._tiles[camera_id]
        tile.setMinimumSize(640, 480)
        self._expand_layout.addWidget(tile)

    def _on_drag_started(self, camera_id: str) -> None:
        self._drag_source = camera_id

    def complete_drag(self, target_id: str) -> None:
        if not self._drag_source or self._drag_source == target_id:
            self._drag_source = None
            return
        src_idx = self._order.index(self._drag_source)
        tgt_idx = self._order.index(target_id)
        self._order.insert(tgt_idx, self._order.pop(src_idx))
        self._drag_source = None
        self._rebuild_grid()
        self.order_changed.emit(self._order.copy())

    def _rebuild_grid(self) -> None:
        while self._grid_layout.count():
            item = self._grid_layout.takeAt(0)
            if item.layout():
                sub_layout = item.layout()
                while sub_layout.count():
                    sub = sub_layout.takeAt(0)
                    if sub.widget():
                        sub.widget().setParent(self._grid_host)

        count = len(self._order)
        cols = 2 if count <= 4 else 3
        rows = math.ceil(count / cols) if count else 1

        row_layouts: list[QHBoxLayout] = []
        for r in range(rows):
            row = QHBoxLayout()
            row.setSpacing(8)
            self._grid_layout.addLayout(row)
            row_layouts.append(row)

        for i, cid in enumerate(self._order):
            tile = self._tiles[cid]
            tile.setMinimumSize(280, 200)
            row_layouts[i // cols].addWidget(tile)

        self._grid_layout.addStretch()
