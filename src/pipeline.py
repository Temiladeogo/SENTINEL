"""Main processing pipeline orchestrator."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable, Optional

import yaml

from src.alert_system import AlertSystem
from src.anomaly_engine import AnomalyEngine
from src.anomaly_manager import AnomalyManager
from src.camera_manager import CameraManager
from src.database import Database
from src.models import CameraConfig, FramePacket
from src.object_detector import ObjectDetector
from src.tracker import MultiObjectTracker
from src.visualizer import draw_line, draw_tracks


class SurveillancePipeline:
    def __init__(self, config_path: str = "config.yaml") -> None:
        with Path(config_path).open(encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        db_path = self.config.get("database", {}).get("path", "data/surveillance.db")
        self.database = Database(db_path)
        self.camera_manager = CameraManager()
        self.detector = ObjectDetector(
            model_path=self.config.get("detection", {}).get("yolo_model", "models/yolov8n.pt"),
            confidence_threshold=self.config.get("detection", {}).get("confidence_threshold", 0.5),
        )
        self.tracker = MultiObjectTracker()
        self.anomaly_engine = AnomalyEngine(self.config)
        self.anomaly_manager = AnomalyManager()
        self.alert_system = AlertSystem(self.config, self.database)

        self.anomaly_manager.on_alert(self.alert_system.handle_alert)

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._frame_callbacks: list[Callable[[FramePacket], None]] = []
        self._anomaly_callbacks: list[Callable] = []
        self._latest_packets: dict[str, FramePacket] = {}
        self._lock = threading.Lock()

        self._load_cameras()

    def _load_cameras(self) -> None:
        for cam in self.config.get("cameras", []):
            # Always register in database so the GUI shows all 4 tiles
            self.database.register_camera(
                cam["id"], cam["name"], str(cam.get("stream", "")), cam.get("location", "")
            )
            # Only open a stream if not inactive
            if str(cam.get("stream", "")).lower() == "inactive":
                continue
            cfg = CameraConfig(camera_id=cam["id"], name=cam["name"], stream=cam["stream"])
            self.camera_manager.add_camera(cfg)

    def on_frame(self, callback: Callable[[FramePacket], None]) -> None:
        self._frame_callbacks.append(callback)

    def on_anomaly(self, callback: Callable) -> None:
        self._anomaly_callbacks.append(callback)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._process_loop, daemon=True, name="pipeline")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self.camera_manager.stop_all()

    def get_latest_packet(self, camera_id: str) -> Optional[FramePacket]:
        with self._lock:
            return self._latest_packets.get(camera_id)

    def get_camera_ids(self) -> list[str]:
        return self.camera_manager.list_cameras()

    def _process_loop(self) -> None:
        while self._running:
            for camera_id in self.camera_manager.list_cameras():
                frame, ts = self.camera_manager.get_frame(camera_id)
                if frame is None:
                    continue

                self.alert_system.buffer_frame(camera_id, frame)
                detections = self.detector.detect_people(frame)
                tracks = self.tracker.update(camera_id, detections, frame)
                raw_events = self.anomaly_engine.process(camera_id, frame, tracks)
                accepted = self.anomaly_manager.process(raw_events)

                annotated = draw_tracks(frame, tracks, accepted)
                line_cfg = self.config.get("detection", {}).get("line_crossing", {}).get(camera_id)
                if line_cfg and len(line_cfg) == 2:
                    annotated = draw_line(annotated, tuple(line_cfg[0]), tuple(line_cfg[1]))

                packet = FramePacket(
                    camera_id=camera_id,
                    frame=annotated,
                    timestamp=ts or time.time(),
                    tracks=tracks,
                    anomalies=accepted,
                    raw_frame=frame,
                )
                with self._lock:
                    self._latest_packets[camera_id] = packet

                for cb in self._frame_callbacks:
                    try:
                        cb(packet)
                    except Exception:
                        pass
                for event in accepted:
                    for cb in self._anomaly_callbacks:
                        try:
                            cb(event)
                        except Exception as exc:
                            print(f"[Pipeline] Anomaly callback failed: {exc}")

            time.sleep(0.03)

    def add_camera(self, camera_id: str, name: str, stream: str | int) -> None:
        cfg = CameraConfig(camera_id=camera_id, name=name, stream=stream)
        self.camera_manager.add_camera(cfg)
        self.database.register_camera(camera_id, name, str(stream))

    def remove_camera(self, camera_id: str) -> None:
        self.camera_manager.remove_camera(camera_id)
        self.tracker.remove_camera(camera_id)

    def reload_config(self, config_path: str = "config.yaml") -> None:
        with Path(config_path).open(encoding="utf-8") as f:
            self.config = yaml.safe_load(f)