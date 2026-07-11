"""SENTINEL surveillance dashboard — main window and entry point."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from src.alert_panel import AlertPanelWidget
from src.camera_widget import CameraGridWidget
from src.gui_signals import GuiSignals
from src.gui_styles import (
    ACCENT_AMBER,
    ACCENT_GREEN,
    ACCENT_RED,
    BG_SECONDARY,
    BORDER,
    GLOBAL_STYLESHEET,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from src.models import AnomalyEvent, AnomalyStatus
from src.pipeline import SurveillancePipeline
from src.settings_panel import SettingsPanel


class TopBar(QWidget):
    """Navigation bar with branding, counters, status dot, and settings."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(52)
        self.setStyleSheet(f"background: {BG_SECONDARY}; border-bottom: 1px solid {BORDER};")

        self._status_dot = QLabel("●")
        self._status_dot.setStyleSheet(f"color: {ACCENT_GREEN}; font-size: 18px;")

        brand = QLabel("SENTINEL")
        brand.setStyleSheet(f"color: {TEXT_PRIMARY}; font-weight: 800; font-size: 18px; letter-spacing: 2px;")

        self._camera_count = QLabel("Cameras: 0 Active")
        self._alert_count = QLabel("Alerts: 0")
        self._camera_count.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self._alert_count.setStyleSheet(f"color: {TEXT_SECONDARY};")

        self._settings_btn = QPushButton("Settings")
        self._settings_btn.setFixedWidth(100)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 0, 16, 0)
        layout.addWidget(self._status_dot)
        layout.addWidget(brand)
        layout.addSpacing(24)
        layout.addWidget(self._camera_count)
        layout.addSpacing(16)
        layout.addWidget(self._alert_count)
        layout.addStretch()
        layout.addWidget(self._settings_btn)

    def set_camera_count(self, count: int) -> None:
        self._camera_count.setText(f"Cameras: {count} Active")

    def set_alert_count(self, count: int) -> None:
        self._alert_count.setText(f"Alerts: {count}")
        color = ACCENT_RED if count > 0 else TEXT_SECONDARY
        self._alert_count.setStyleSheet(f"color: {color}; font-weight: {'700' if count else '400'};")

    def set_status(self, level: str) -> None:
        colors = {"ok": ACCENT_GREEN, "warning": ACCENT_AMBER, "critical": ACCENT_RED}
        self._status_dot.setStyleSheet(f"color: {colors.get(level, ACCENT_GREEN)}; font-size: 18px;")


class StatusBarWidget(QStatusBar):
    """Bottom status bar with system health, FPS, tracks, and storage."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._health = QLabel("System OK")
        self._last_alert = QLabel("Last Alert: —")
        self._tracks = QLabel("Active Tracks: 0")
        self._fps = QLabel("FPS: —")
        self._storage = QLabel("Storage: —")

        for lbl in [self._health, self._last_alert, self._tracks, self._fps, self._storage]:
            lbl.setStyleSheet(f"color: {TEXT_SECONDARY}; padding: 0 12px;")

        self.addWidget(self._health)
        self.addWidget(self._last_alert)
        self.addWidget(self._tracks)
        self.addWidget(self._fps)
        self.addWidget(self._storage)

    def update_stats(
        self,
        health: str,
        last_alert: Optional[datetime],
        active_tracks: int,
        avg_fps: float,
        storage_pct: float,
    ) -> None:
        health_colors = {"OK": ACCENT_GREEN, "Warning": ACCENT_AMBER, "Critical": ACCENT_RED}
        self._health.setText(f"System {health}")
        self._health.setStyleSheet(f"color: {health_colors.get(health, TEXT_SECONDARY)}; padding: 0 12px;")

        if last_alert:
            self._last_alert.setText(f"Last Alert: {last_alert.strftime('%H:%M:%S')}")
        else:
            self._last_alert.setText("Last Alert: —")

        self._tracks.setText(f"Active Tracks: {active_tracks}")
        self._fps.setText(f"FPS: {avg_fps:.0f}")
        self._storage.setText(f"Storage: {storage_pct:.0f}%")


class SurveillanceDashboard(QMainWindow):
    """Primary SENTINEL monitoring interface."""

    def __init__(self, pipeline: SurveillancePipeline, config_path: str = "config.yaml") -> None:
        super().__init__()
        self.pipeline = pipeline
        self.config_path = config_path
        self.signals = GuiSignals()
        self._fps_samples: dict[str, float] = {}
        self._pending_clips: dict[str, AnomalyEvent] = {}

        self.setWindowTitle("SENTINEL — Surveillance Dashboard")
        self.resize(1440, 900)
        self.setStyleSheet(GLOBAL_STYLESHEET)

        self._top_bar = TopBar()
        self._camera_grid = CameraGridWidget()
        self._alert_panel = AlertPanelWidget()

        cameras = self.pipeline.database.list_cameras()
        self._camera_grid.set_cameras(cameras)
        self._alert_panel.set_camera_meta(cameras)
        self._top_bar.set_camera_count(len(cameras))

        self._alert_panel.load_from_db(self.pipeline.database.list_anomalies(limit=50))
        self._top_bar.set_alert_count(self._alert_panel.active_count())
        self._update_system_status()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        feed_wrapper = QWidget()
        feed_layout = QVBoxLayout(feed_wrapper)
        feed_layout.setContentsMargins(8, 8, 4, 8)
        feed_layout.addWidget(self._camera_grid)
        splitter.addWidget(feed_wrapper)
        splitter.addWidget(self._alert_panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        central = QWidget()
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(self._top_bar)
        central_layout.addWidget(splitter, stretch=1)
        self.setCentralWidget(central)

        self._status_bar = StatusBarWidget()
        self.setStatusBar(self._status_bar)

        self._top_bar._settings_btn.clicked.connect(self._open_settings)
        self._alert_panel.alert_acknowledged.connect(self._on_alert_acknowledged)
        self._alert_panel.track_camera.connect(self._camera_grid.focus_camera)
        self._camera_grid.camera_focus.connect(lambda cid: self.signals.camera_focus.emit(cid))

        self._connect_pipeline()

        self._refresh_timer = QTimer(self)
        self._refresh_timer.timeout.connect(self._refresh_feeds)
        self._refresh_timer.start(33)

        self._stats_timer = QTimer(self)
        self._stats_timer.timeout.connect(self._update_status_bar)
        self._stats_timer.start(1000)

        self._clip_poll_timer = QTimer(self)
        self._clip_poll_timer.timeout.connect(self._poll_clip_updates)
        self._clip_poll_timer.start(2000)

        self.pipeline.start()
        self.signals.pipeline_started.emit()

    def _connect_pipeline(self) -> None:
        self.signals.frame_ready.connect(self._on_frame)
        self.signals.anomaly_detected.connect(self._on_anomaly)
        self.pipeline.on_frame(lambda pkt: self.signals.frame_ready.emit(pkt))
        self.pipeline.on_anomaly(lambda evt: self.signals.anomaly_detected.emit(evt))

    def _on_frame(self, packet) -> None:
        self._camera_grid.update_packet(packet)
        tile = self._camera_grid._tiles.get(packet.camera_id)
        if tile and tile._fps > 0:
            self._fps_samples[packet.camera_id] = tile._fps

    def _on_anomaly(self, event: AnomalyEvent) -> None:
        self._camera_grid.flash_camera(event.camera_id)
        card = self._alert_panel.add_alert(event)
        if not event.clip_path:
            self._pending_clips[event.anomaly_id] = event
        self._top_bar.set_alert_count(self._alert_panel.active_count())
        self._update_system_status()
        self.signals.anomaly_detected.emit(event)

    def _on_alert_acknowledged(self, anomaly_id: str) -> None:
        self.pipeline.database.update_anomaly_status(anomaly_id, AnomalyStatus.ACKNOWLEDGED)
        card = self._alert_panel._cards.get(anomaly_id)
        if card and card.event.track_id is not None:
            self._camera_grid.acknowledge_track(card.event.camera_id, card.event.track_id)
        self._top_bar.set_alert_count(self._alert_panel.active_count())
        self._update_system_status()
        self.signals.anomaly_acknowledged.emit(anomaly_id)

    def _poll_clip_updates(self) -> None:
        for anomaly_id, event in list(self._pending_clips.items()):
            records = self.pipeline.database.list_anomalies(limit=20)
            for rec in records:
                if rec["anomaly_id"] == anomaly_id and rec.get("clip_path"):
                    card = self._alert_panel._cards.get(anomaly_id)
                    if card:
                        card.update_clip(rec["clip_path"])
                    event.clip_path = rec["clip_path"]
                    del self._pending_clips[anomaly_id]
                    break

    def _refresh_feeds(self) -> None:
        for cam_id in self.pipeline.get_camera_ids():
            packet = self.pipeline.get_latest_packet(cam_id)
            if packet:
                self._on_frame(packet)

    def _update_system_status(self) -> None:
        active = self._alert_panel.active_count()
        if active >= 3:
            self._top_bar.set_status("critical")
        elif active > 0:
            self._top_bar.set_status("warning")
        else:
            self._top_bar.set_status("ok")

    def _update_status_bar(self) -> None:
        active_alerts = self._alert_panel.active_count()
        health = "Critical" if active_alerts >= 3 else ("Warning" if active_alerts else "OK")

        total_tracks = 0
        for cam_id in self.pipeline.get_camera_ids():
            packet = self.pipeline.get_latest_packet(cam_id)
            if packet:
                total_tracks += len(packet.tracks)

        avg_fps = sum(self._fps_samples.values()) / max(len(self._fps_samples), 1)
        storage_pct = self._calc_storage_pct()
        last_alert = self._alert_panel.last_alert_time()

        self._status_bar.update_stats(health, last_alert, total_tracks, avg_fps, storage_pct)

    def _calc_storage_pct(self) -> float:
        clips_dir = Path(self.pipeline.config.get("logging", {}).get("clips_dir", "data/clips"))
        if not clips_dir.exists():
            return 0.0
        total_bytes = sum(f.stat().st_size for f in clips_dir.glob("**/*") if f.is_file())
        max_bytes = 500 * 1024 * 1024  # 500 MB reference cap for display
        return min(100.0, (total_bytes / max_bytes) * 100)

    def _open_settings(self) -> None:
        dialog = SettingsPanel(
            self.pipeline.config,
            self.pipeline.database,
            self.config_path,
            self,
        )
        dialog.settings_saved.connect(self._on_settings_saved)
        dialog.exec()

    def _on_settings_saved(self) -> None:
        self.pipeline.reload_config(self.config_path)
        cameras = self.pipeline.database.list_cameras()
        self._camera_grid.set_cameras(cameras)
        self._alert_panel.set_camera_meta(cameras)
        self._top_bar.set_camera_count(len(cameras))
        self.signals.settings_changed.emit()

    def closeEvent(self, event) -> None:
        self.pipeline.stop()
        self.signals.pipeline_stopped.emit()
        super().closeEvent(event)


def run_dashboard(config_path: str = "config.yaml") -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    from src.model_weights import ensure_yolo_weights
    import yaml

    with Path(config_path).open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model_path = cfg.get("detection", {}).get("yolo_model", "models/yolov8n.pt")
    ensure_yolo_weights(model_path)

    pipeline = SurveillancePipeline(config_path)
    window = SurveillanceDashboard(pipeline, config_path)
    window.show()
    sys.exit(app.exec())
