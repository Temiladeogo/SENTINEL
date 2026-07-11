"""Settings modal for camera management, thresholds, faces, and notifications."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.database import Database
from src.gui_styles import BG_SECONDARY, TEXT_SECONDARY


class LinePreviewWidget(QLabel):
    """Click-drag line drawing preview for virtual boundary configuration."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(400, 240)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background: #0d1117; border: 1px solid #30363d;")
        self.setText("Select a camera and drag to define line")
        self._p1: Optional[tuple[int, int]] = None
        self._p2: Optional[tuple[int, int]] = None
        self._drawing = False

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._p1 = (int(event.position().x()), int(event.position().y()))
            self._p2 = self._p1
            self._drawing = True

    def mouseMoveEvent(self, event) -> None:
        if self._drawing:
            self._p2 = (int(event.position().x()), int(event.position().y()))
            self._redraw()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drawing = False
            self._p2 = (int(event.position().x()), int(event.position().y()))
            self._redraw()

    def get_line(self) -> Optional[list[tuple[int, int]]]:
        if self._p1 and self._p2:
            return [self._p1, self._p2]
        return None

    def _redraw(self) -> None:
        from PySide6.QtGui import QPainter, QPen

        pixmap = self.pixmap()
        if pixmap is None or pixmap.isNull():
            pixmap = self.grab()
        painter = QPainter(pixmap)
        pen = QPen(Qt.GlobalColor.yellow)
        pen.setWidth(2)
        painter.setPen(pen)
        if self._p1 and self._p2:
            painter.drawLine(self._p1[0], self._p1[1], self._p2[0], self._p2[1])
        painter.end()
        self.setPixmap(pixmap)


class SettingsPanel(QDialog):
    """Modal settings dialog with tabbed configuration sections."""

    settings_saved = Signal()

    def __init__(
        self,
        config: dict[str, Any],
        database: Database,
        config_path: str = "config.yaml",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.database = database
        self.config_path = config_path
        self.setWindowTitle("SENTINEL Settings")
        self.setMinimumSize(640, 520)
        self.setStyleSheet(f"background: {BG_SECONDARY};")

        tabs = QTabWidget()

        tabs.addTab(self._build_cameras_tab(), "Cameras")
        tabs.addTab(self._build_detection_tab(), "Detection")
        tabs.addTab(self._build_faces_tab(), "Known Faces")
        tabs.addTab(self._build_notifications_tab(), "Notifications")
        tabs.addTab(self._build_line_tab(), "Line Crossing")

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(tabs)
        layout.addWidget(buttons)

    def _build_cameras_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)

        self._cam_table = QTableWidget(0, 4)
        self._cam_table.setHorizontalHeaderLabels(["ID", "Name", "Location", "Stream"])
        for cam in self.database.list_cameras():
            self._add_cam_row(cam)

        form = QFormLayout()
        self._new_cam_id = QLineEdit()
        self._new_cam_name = QLineEdit()
        self._new_cam_loc = QLineEdit()
        self._new_cam_stream = QLineEdit("0")
        form.addRow("Camera ID", self._new_cam_id)
        form.addRow("Name", self._new_cam_name)
        form.addRow("Location", self._new_cam_loc)
        form.addRow("Stream URL / index", self._new_cam_stream)

        add_btn = QPushButton("Add Camera")
        add_btn.clicked.connect(self._add_camera_row)
        form.addRow(add_btn)

        layout.addWidget(QLabel("Registered Cameras"))
        layout.addWidget(self._cam_table)
        layout.addLayout(form)
        return widget

    def _build_detection_tab(self) -> QWidget:
        widget = QWidget()
        form = QFormLayout(widget)
        anomaly = self.config.get("anomaly", {})

        self._loiter_slider = QSlider(Qt.Orientation.Horizontal)
        self._loiter_slider.setRange(5, 120)
        self._loiter_slider.setValue(int(anomaly.get("loitering_threshold_seconds", 30)))
        self._loiter_label = QLabel(f"{self._loiter_slider.value()}s")
        self._loiter_slider.valueChanged.connect(lambda v: self._loiter_label.setText(f"{v}s"))

        self._aggression_spin = QDoubleSpinBox()
        self._aggression_spin.setRange(0.1, 1.0)
        self._aggression_spin.setSingleStep(0.05)
        self._aggression_spin.setValue(float(anomaly.get("aggression_confidence_threshold", 0.75)))

        self._confidence_spin = QDoubleSpinBox()
        self._confidence_spin.setRange(0.1, 1.0)
        self._confidence_spin.setSingleStep(0.05)
        self._confidence_spin.setValue(
            float(self.config.get("detection", {}).get("confidence_threshold", 0.5))
        )

        loiter_row = QHBoxLayout()
        loiter_row.addWidget(self._loiter_slider)
        loiter_row.addWidget(self._loiter_label)

        form.addRow("Loitering threshold", loiter_row)
        form.addRow("Aggression confidence", self._aggression_spin)
        form.addRow("Detection confidence", self._confidence_spin)
        return widget

    def _build_faces_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)

        self._faces_table = QTableWidget(0, 3)
        self._faces_table.setHorizontalHeaderLabels(["Face ID", "Name", "Role"])
        for face in self.database.get_known_faces():
            self._add_face_row(face)

        form = QFormLayout()
        self._face_id = QLineEdit()
        self._face_name = QLineEdit()
        self._face_role = QLineEdit()
        form.addRow("Face ID", self._face_id)
        form.addRow("Name", self._face_name)
        form.addRow("Role", self._face_role)

        add_face_btn = QPushButton("Add Face")
        add_face_btn.clicked.connect(self._add_face)
        form.addRow(add_face_btn)

        layout.addWidget(self._faces_table)
        layout.addLayout(form)
        return widget

    def _build_notifications_tab(self) -> QWidget:
        widget = QWidget()
        form = QFormLayout(widget)
        alerts = self.config.get("alerts", {})
        email = alerts.get("email", {})
        sms = alerts.get("sms", {})

        self._email_enabled = QCheckBox("Enable email alerts")
        self._email_enabled.setChecked(bool(email.get("enabled")))
        self._email_recipient = QLineEdit(email.get("recipient", ""))

        self._sms_enabled = QCheckBox("Enable SMS alerts")
        self._sms_enabled.setChecked(bool(sms.get("enabled")))
        self._sms_to = QLineEdit(sms.get("twilio_to", ""))

        form.addRow(self._email_enabled)
        form.addRow("Email recipient", self._email_recipient)
        form.addRow(self._sms_enabled)
        form.addRow("SMS recipient", self._sms_to)
        return widget

    def _build_line_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        self._line_preview = LinePreviewWidget()
        hint = QLabel("Click and drag on the preview to define a virtual line boundary.")
        hint.setStyleSheet(f"color: {TEXT_SECONDARY};")
        layout.addWidget(hint)
        layout.addWidget(self._line_preview)
        return widget

    def _add_cam_row(self, cam: dict) -> None:
        row = self._cam_table.rowCount()
        self._cam_table.insertRow(row)
        for col, key in enumerate(["camera_id", "name", "location", "stream_url"]):
            self._cam_table.setItem(row, col, QTableWidgetItem(str(cam.get(key, ""))))

    def _add_camera_row(self) -> None:
        cid = self._new_cam_id.text().strip()
        if not cid:
            return
        name = self._new_cam_name.text().strip() or cid
        loc = self._new_cam_loc.text().strip()
        stream = self._new_cam_stream.text().strip() or "0"
        self.database.register_camera(cid, name, stream, loc)
        self._add_cam_row({"camera_id": cid, "name": name, "location": loc, "stream_url": stream})
        self._new_cam_id.clear()
        self._new_cam_name.clear()
        self._new_cam_loc.clear()

    def _add_face_row(self, face: dict) -> None:
        row = self._faces_table.rowCount()
        self._faces_table.insertRow(row)
        for col, key in enumerate(["face_id", "name", "role"]):
            self._faces_table.setItem(row, col, QTableWidgetItem(str(face.get(key, ""))))

    def _add_face(self) -> None:
        fid = self._face_id.text().strip()
        name = self._face_name.text().strip()
        if not fid or not name:
            return
        role = self._face_role.text().strip()
        self.database.add_known_face(fid, name, role)
        self._add_face_row({"face_id": fid, "name": name, "role": role})
        self._face_id.clear()
        self._face_name.clear()
        self._face_role.clear()

    def _save(self) -> None:
        self.config.setdefault("anomaly", {})
        self.config["anomaly"]["loitering_threshold_seconds"] = self._loiter_slider.value()
        self.config["anomaly"]["aggression_confidence_threshold"] = self._aggression_spin.value()
        self.config.setdefault("detection", {})
        self.config["detection"]["confidence_threshold"] = self._confidence_spin.value()

        alerts = self.config.setdefault("alerts", {})
        alerts.setdefault("email", {})
        alerts["email"]["enabled"] = self._email_enabled.isChecked()
        alerts["email"]["recipient"] = self._email_recipient.text().strip()
        alerts.setdefault("sms", {})
        alerts["sms"]["enabled"] = self._sms_enabled.isChecked()
        alerts["sms"]["twilio_to"] = self._sms_to.text().strip()

        line = self._line_preview.get_line()
        if line:
            cam_rows = self.database.list_cameras()
            if cam_rows:
                cam_id = cam_rows[0]["camera_id"]
                self.config.setdefault("detection", {}).setdefault("line_crossing", {})
                self.config["detection"]["line_crossing"][cam_id] = line

        path = Path(self.config_path)
        with path.open("w", encoding="utf-8") as f:
            yaml.dump(self.config, f, default_flow_style=False)

        self.settings_saved.emit()
        self.accept()
