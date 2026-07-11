"""Inline anomaly clip playback widget for alert cards."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from src.gui_styles import BG_TERTIARY, BORDER, TEXT_MUTED, TEXT_SECONDARY


def _cv_to_pixmap(frame: np.ndarray, width: int, height: int) -> QPixmap:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg).scaled(
        width, height, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
    )


class ClipPlayerWidget(QWidget):
    """Mini video player with scrub bar, timestamp overlay, and export."""

    playback_finished = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._cap: Optional[cv2.VideoCapture] = None
        self._clip_path: Optional[str] = None
        self._total_frames = 0
        self._current_frame = 0
        self._fps = 15.0
        self._playing = False
        self._expanded = False

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._next_frame)

        self._display = QLabel("Click thumbnail to play clip")
        self._display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._display.setMinimumHeight(120)
        self._display.setStyleSheet(
            f"background-color: {BG_TERTIARY}; border: 1px solid {BORDER}; "
            f"color: {TEXT_MUTED}; border-radius: 6px;"
        )

        self._time_label = QLabel("00:00 / 00:00")
        self._time_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")

        self._scrub = QSlider(Qt.Orientation.Horizontal)
        self._scrub.setRange(0, 0)
        self._scrub.sliderReleased.connect(self._on_scrub)

        self._play_btn = QPushButton("Play")
        self._play_btn.clicked.connect(self._toggle_play)
        self._export_btn = QPushButton("Export")
        self._export_btn.clicked.connect(self._export_clip)

        controls = QHBoxLayout()
        controls.addWidget(self._play_btn)
        controls.addWidget(self._scrub, stretch=1)
        controls.addWidget(self._time_label)
        controls.addWidget(self._export_btn)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._display)

        self._controls_widget = QWidget()
        self._controls_widget.setLayout(controls)
        self._controls_widget.hide()
        layout.addWidget(self._controls_widget)

    def set_thumbnail(self, frame: np.ndarray) -> None:
        if frame is not None and frame.size > 0:
            pixmap = _cv_to_pixmap(frame, self._display.width() or 320, self._display.height() or 120)
            self._display.setPixmap(pixmap)
            self._display.setText("")

    def load_clip(self, clip_path: str) -> None:
        self.stop()
        self._clip_path = clip_path
        if not clip_path or not Path(clip_path).exists():
            self._display.setText("No clip available")
            self._controls_widget.hide()
            return
        self._cap = cv2.VideoCapture(clip_path)
        self._total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 15.0)
        self._current_frame = 0
        self._scrub.setRange(0, max(0, self._total_frames - 1))
        self._update_time_label()
        ok, frame = self._cap.read()
        if ok:
            self._show_frame(frame)
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._controls_widget.show()

    def expand(self) -> None:
        self._expanded = True
        self._display.setMinimumHeight(200)
        self._controls_widget.show()

    def collapse(self) -> None:
        self._expanded = False
        self.stop()
        self._display.setMinimumHeight(120)
        if self._clip_path:
            self._cap = cv2.VideoCapture(self._clip_path)
            self._total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            ok, frame = self._cap.read()
            if ok:
                self._show_frame(frame)
        self._controls_widget.hide()

    def play(self) -> None:
        if not self._cap and self._clip_path:
            self.load_clip(self._clip_path)
        if not self._cap:
            return
        self._playing = True
        self._play_btn.setText("Pause")
        interval = max(1, int(1000 / self._fps))
        self._timer.start(interval)

    def stop(self) -> None:
        self._playing = False
        self._timer.stop()
        self._play_btn.setText("Play")
        if self._cap:
            self._cap.release()
            self._cap = None

    def _toggle_play(self) -> None:
        if self._playing:
            self._playing = False
            self._timer.stop()
            self._play_btn.setText("Play")
        else:
            self.play()

    def _next_frame(self) -> None:
        if not self._cap:
            return
        ok, frame = self._cap.read()
        if not ok:
            self._timer.stop()
            self._playing = False
            self._play_btn.setText("Play")
            self.playback_finished.emit()
            if self._clip_path:
                self._cap = cv2.VideoCapture(self._clip_path)
                self._current_frame = 0
            return
        self._current_frame = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))
        self._scrub.setValue(self._current_frame)
        self._update_time_label()
        self._show_frame(frame)

    def _show_frame(self, frame: np.ndarray) -> None:
        w = max(self._display.width(), 320)
        h = max(self._display.height(), 120)
        self._display.setPixmap(_cv_to_pixmap(frame, w, h))

    def _on_scrub(self) -> None:
        if not self._clip_path:
            return
        pos = self._scrub.value()
        if not self._cap:
            self._cap = cv2.VideoCapture(self._clip_path)
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ok, frame = self._cap.read()
        if ok:
            self._current_frame = pos
            self._update_time_label()
            self._show_frame(frame)

    def _update_time_label(self) -> None:
        cur = self._current_frame / self._fps if self._fps else 0
        total = self._total_frames / self._fps if self._fps else 0
        self._time_label.setText(f"{_fmt_time(cur)} / {_fmt_time(total)}")

    def _export_clip(self) -> None:
        if not self._clip_path or not Path(self._clip_path).exists():
            return
        dest, _ = QFileDialog.getSaveFileName(
            self, "Export Clip", str(Path(self._clip_path).name), "Video (*.mp4)"
        )
        if dest:
            shutil.copy2(self._clip_path, dest)


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"
