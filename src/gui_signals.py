"""Centralized Qt signal definitions for cross-thread GUI communication."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal


class GuiSignals(QObject):
    """Singleton-style signal hub bridging pipeline threads and the GUI."""

    frame_ready = Signal(object)           # FramePacket
    anomaly_detected = Signal(object)      # AnomalyEvent
    anomaly_acknowledged = Signal(str)     # anomaly_id
    camera_focus = Signal(str)             # camera_id
    settings_changed = Signal()
    pipeline_started = Signal()
    pipeline_stopped = Signal()
