# Final Project — AI Surveillance & Anomaly Detection System

Real-time AI-powered surveillance with multi-camera support, behavioral anomaly detection, facial recognition, and a PySide6 dashboard.

## Features

- **Multi-camera streaming** — concurrent RTSP/USB feeds via threaded frame buffers
- **YOLOv8 detection** — people, vehicles, bags, and more
- **Deep SORT tracking** — persistent track IDs across frames
- **6 anomaly detectors** — sudden movement, loitering, abnormal trajectories, line crossing, face matching, aggressive behaviour
- **Alert system** — SQLite + JSON/CSV logs, video clip recording, optional email/SMS
- **GUI dashboard** — live feed grid, anomaly log, clip replay, alert banner

## Setup

```powershell
cd "C:\Users\DELL\Desktop\Temi's Stuff\Work\School Work\Project"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Configuration

Edit `config.yaml` to set camera streams, detection thresholds, line-crossing coordinates, and alert settings.

## Run

```powershell
# Launch GUI dashboard
python main.py

# Headless mode (no GUI)
python main.py --headless

# Custom config
python main.py --config config.yaml
```

## Face recognition training

```powershell
python scripts/capture_faces.py --label "John" --camera 0
python scripts/train_faces.py --root data/faces
```

## Project structure

```
Project/
├── config.yaml              # Camera, detection, anomaly, alert settings
├── main.py                  # Entry point
├── src/
│   ├── camera_manager.py    # Multi-camera threading
│   ├── object_detector.py   # YOLOv8 wrapper
│   ├── tracker.py           # Deep SORT tracking
│   ├── anomaly_engine.py    # All 6 anomaly detectors
│   ├── anomaly_manager.py   # Lifecycle + alert emission
│   ├── alert_system.py      # Logging, clips, email/SMS
│   ├── database.py          # SQLite via SQLAlchemy
│   ├── gui_dashboard.py     # PySide6 dashboard
│   ├── pipeline.py          # Main orchestrator
│   ├── visualizer.py        # Frame annotation
│   └── models.py            # Shared data types
├── scripts/
│   ├── capture_faces.py
│   └── train_faces.py
├── data/
│   ├── clips/               # Anomaly video clips
│   ├── logs/                # JSON/CSV event logs
│   └── faces/               # Face training images
└── models/                  # Trained weights
```

## Open workspace

Open `Final Project.code-workspace` in Cursor/VS Code.
