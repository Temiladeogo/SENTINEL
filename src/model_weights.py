"""Ensure YOLO weights exist locally before loading."""

from __future__ import annotations

import ssl
import urllib.request
from pathlib import Path


def ensure_yolo_weights(model_path: str = "C:/SentinelModels/yolov8n.pt") -> Path:
    path = Path(model_path)
    if not path.is_absolute():
        root = Path(__file__).resolve().parents[1]
        path = root / path
    if path.exists() and path.stat().st_size > 1_000_000:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    with urllib.request.urlopen(url, context=ctx) as resp, path.open("wb") as out:
        out.write(resp.read())
    return path