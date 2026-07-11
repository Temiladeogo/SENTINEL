import torch
import urllib.request
import ssl
from pathlib import Path

url = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-pose.pt"
dest = Path("C:/SentinelModels/yolov8n-pose.pt")

print("Downloading yolov8n-pose.pt ...")
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

with urllib.request.urlopen(url, context=ctx) as resp, dest.open("wb") as out:
    out.write(resp.read())

print(f"Saved to {dest}")