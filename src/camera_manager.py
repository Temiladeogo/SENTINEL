"""Multi-camera stream manager with threaded frame buffers."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from src.models import CameraConfig


class CameraStream:
    """Captures frames from a single camera in a background thread."""

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._timestamp: float = 0.0
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._read_failures = 0

    def _open_capture(self) -> cv2.VideoCapture:
        stream = self.config.stream
        if isinstance(stream, str) and stream.isdigit():
            stream = int(stream)
        if isinstance(stream, int):
            cap = cv2.VideoCapture(stream, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(stream)
        else:
            cap = cv2.VideoCapture(stream)
        if isinstance(stream, int) and cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def start(self) -> None:
        if self._running:
            return
        self._cap = self._open_capture()
        self._running = True
        if not self._cap.isOpened():
            self._logger_warning()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True, name=f"cam-{self.config.camera_id}")
        self._thread.start()

    def _logger_warning(self) -> None:
        import logging

        logging.getLogger("surveillance.camera").warning(
            "Camera %s unavailable (%s) — showing placeholder feed",
            self.config.camera_id,
            self.config.stream,
        )

    def _capture_loop(self) -> None:
        consecutive_failures = 0
        max_consecutive_failures = 30  # allow many transient WiFi drops before giving up
        reconnect_failures = 0
        max_reconnect_attempts = 5

        while self._running:
            if self._cap is None or not self._cap.isOpened():
                if reconnect_failures >= max_reconnect_attempts:
                    frame = self._placeholder_frame()
                    with self._lock:
                        self._frame = frame
                        self._timestamp = time.time()
                    time.sleep(1.0)  # back off before retrying a fresh reconnect cycle
                    reconnect_failures = 0
                    continue
                self._cap = self._open_capture()
                if not self._cap.isOpened():
                    reconnect_failures += 1
                    time.sleep(0.5)
                    continue
                reconnect_failures = 0
                consecutive_failures = 0
                continue

            ok, frame = self._cap.read()
            if not ok:
                consecutive_failures += 1
                time.sleep(0.03)
                if consecutive_failures >= max_consecutive_failures:
                    # Only reopen after sustained failure, not a single dropped frame
                    self._cap.release()
                    self._cap = None
                    consecutive_failures = 0
                    reconnect_failures += 1
                continue

            consecutive_failures = 0
            self._read_failures = 0
            with self._lock:
                self._frame = frame
                self._timestamp = time.time()

    @staticmethod
    def _placeholder_frame() -> np.ndarray:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:] = (18, 22, 28)
        cv2.putText(
            frame,
            "NO CAMERA SIGNAL",
            (150, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (120, 130, 140),
            2,
            cv2.LINE_AA,
        )
        return frame

    def get_frame(self) -> tuple[Optional[np.ndarray], float]:
        with self._lock:
            if self._frame is None:
                return None, 0.0
            return self._frame.copy(), self._timestamp

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._cap:
            self._cap.release()
            self._cap = None

    @property
    def is_running(self) -> bool:
        return self._running


class CameraManager:
    """Manages multiple camera streams concurrently."""

    def __init__(self) -> None:
        self._streams: dict[str, CameraStream] = {}
        self._stream_keys: dict[str, str] = {}  # camera_id -> shared stream key
        self._shared_streams: dict[str, CameraStream] = {}  # stream key -> capture
        self._lock = threading.Lock()

    @staticmethod
    def _stream_key(stream: str | int) -> str:
        return str(stream)

    def add_camera(self, config: CameraConfig) -> None:
        with self._lock:
            if config.camera_id in self._streams:
                self.remove_camera(config.camera_id)
            key = self._stream_key(config.stream)
            if key not in self._shared_streams:
                stream = CameraStream(config)
                stream.start()
                self._shared_streams[key] = stream
            self._stream_keys[config.camera_id] = key
            self._streams[config.camera_id] = self._shared_streams[key]

    def remove_camera(self, camera_id: str) -> None:
        with self._lock:
            key = self._stream_keys.pop(camera_id, None)
            self._streams.pop(camera_id, None)
            if key and key in self._shared_streams:
                still_used = any(k == key for k in self._stream_keys.values())
                if not still_used:
                    self._shared_streams[key].stop()
                    del self._shared_streams[key]

    def get_frame(self, camera_id: str) -> tuple[Optional[Any], float]:
        with self._lock:
            stream = self._streams.get(camera_id)
        if stream is None:
            return None, 0.0
        return stream.get_frame()

    def list_cameras(self) -> list[str]:
        with self._lock:
            return list(self._streams.keys())

    def stop_all(self) -> None:
        with self._lock:
            ids = list(self._streams.keys())
        for camera_id in ids:
            self.remove_camera(camera_id)

    def on_frame(self, callback: Callable[[str, Any, float], None], interval: float = 0.033) -> threading.Thread:
        """Poll all cameras and invoke callback(camera_id, frame, timestamp)."""

        def _poll() -> None:
            while True:
                with self._lock:
                    items = list(self._streams.items())
                for camera_id, stream in items:
                    if not stream.is_running:
                        continue
                    frame, ts = stream.get_frame()
                    if frame is not None:
                        callback(camera_id, frame, ts)
                time.sleep(interval)

        thread = threading.Thread(target=_poll, daemon=True, name="camera-poll")
        thread.start()
        return thread