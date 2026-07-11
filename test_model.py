import torch

path = r"C:\SentinelModels\yolov8n.pt"
print("Loading from:", path)
ckpt = torch.load(path, map_location="cpu", weights_only=False)
print("Loaded successfully")