"""Alert logging, notifications, and anomaly clip recording."""

from __future__ import annotations

import csv
import json
import logging
import smtplib
import threading
import time
from collections import deque
from datetime import datetime
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from src.database import Database
from src.models import AlertEvent, AnomalyStatus


class AlertSystem:
    def __init__(self, config: dict, database: Database) -> None:
        self.config = config
        self.database = database
        logging_cfg = config.get("logging", {})
        self.clips_dir = Path(logging_cfg.get("clips_dir", "data/clips"))
        self.json_log_path = Path(logging_cfg.get("json_log_path", "data/logs/events.jsonl"))
        self.csv_log_path = Path(logging_cfg.get("csv_log_path", "data/logs/events.csv"))
        self.clip_duration = config.get("anomaly", {}).get("clip_duration_seconds", 20)
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        self.json_log_path.parent.mkdir(parents=True, exist_ok=True)

        self._frame_buffers: dict[str, deque] = {}
        self._writers: dict[str, cv2.VideoWriter] = {}
        self._lock = threading.Lock()
        self._logger = logging.getLogger("surveillance.alerts")
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
            self._logger.addHandler(handler)
            self._logger.setLevel(logging.INFO)

        self._ensure_csv_header()

    def _ensure_csv_header(self) -> None:
        if not self.csv_log_path.exists():
            with self.csv_log_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(
                    ["anomaly_id", "camera_id", "track_id", "type", "timestamp", "face_id", "status", "clip_path"]
                )

    def buffer_frame(self, camera_id: str, frame: np.ndarray) -> None:
        with self._lock:
            if camera_id not in self._frame_buffers:
                self._frame_buffers[camera_id] = deque(maxlen=int(self.clip_duration * 30))
            self._frame_buffers[camera_id].append(frame.copy())

    def handle_alert(self, alert: AlertEvent) -> None:
        event = alert.anomaly
        self._logger.warning(alert.message)
        self.database.log_anomaly(event)
        self._write_json_log(event, alert.message)
        self._write_csv_log(event)
        clip_path = self._save_clip(event.camera_id, event.anomaly_id)
        if clip_path:
            event.clip_path = clip_path
            self.database.update_anomaly_status(event.anomaly_id, AnomalyStatus.TRACKING, clip_path)
        self._send_email(alert)
        self._send_sms(alert)

    def _write_json_log(self, event: Any, message: str) -> None:
        record = {
            "anomaly_id": event.anomaly_id,
            "camera_id": event.camera_id,
            "track_id": event.track_id,
            "type": event.anomaly_type.value,
            "timestamp": event.timestamp,
            "face_id": event.face_id,
            "status": event.status.value,
            "message": message,
            "metadata": event.metadata,
        }
        with self.json_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def _write_csv_log(self, event: Any) -> None:
        with self.csv_log_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    event.anomaly_id,
                    event.camera_id,
                    event.track_id,
                    event.anomaly_type.value,
                    event.timestamp,
                    event.face_id,
                    event.status.value,
                    event.clip_path or "",
                ]
            )

    def _save_clip(self, camera_id: str, anomaly_id: str) -> Optional[str]:
        with self._lock:
            frames = list(self._frame_buffers.get(camera_id, []))
        if not frames:
            return None

        h, w = frames[0].shape[:2]
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        clip_path = self.clips_dir / f"{camera_id}_{anomaly_id[:8]}_{ts}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(clip_path), fourcc, 15.0, (w, h))
        for frame in frames[-int(self.clip_duration * 15) :]:
            writer.write(frame)
        writer.release()
        return str(clip_path)

    def _send_email(self, alert: AlertEvent) -> None:
        email_cfg = self.config.get("alerts", {}).get("email", {})
        if not email_cfg.get("enabled"):
            return
        sender = email_cfg.get("sender", "")
        password = email_cfg.get("password", "")
        recipient = email_cfg.get("recipient", "")
        if not all([sender, password, recipient]):
            return
        try:
            msg = MIMEText(alert.message)
            msg["Subject"] = f"Surveillance Alert: {alert.anomaly.anomaly_type.value}"
            msg["From"] = sender
            msg["To"] = recipient
            with smtplib.SMTP(email_cfg.get("smtp_host", "smtp.gmail.com"), email_cfg.get("smtp_port", 587)) as server:
                server.starttls()
                server.login(sender, password)
                server.send_message(msg)
        except Exception as exc:
            self._logger.error("Email alert failed: %s", exc)

    def _send_sms(self, alert: AlertEvent) -> None:
        sms_cfg = self.config.get("alerts", {}).get("sms", {})
        if not sms_cfg.get("enabled"):
            return
        sid = sms_cfg.get("twilio_sid", "")
        token = sms_cfg.get("twilio_token", "")
        from_num = sms_cfg.get("twilio_from", "")
        to_num = sms_cfg.get("twilio_to", "")
        if not all([sid, token, from_num, to_num]):
            return
        try:
            from twilio.rest import Client

            client = Client(sid, token)
            client.messages.create(body=alert.message, from_=from_num, to=to_num)
        except ImportError:
            self._logger.warning("Twilio not installed; SMS alerts disabled.")
        except Exception as exc:
            self._logger.error("SMS alert failed: %s", exc)
