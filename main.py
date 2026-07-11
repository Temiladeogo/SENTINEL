"""Final Project — AI surveillance and anomaly detection system."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Surveillance & Anomaly Detection System")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--headless", action="store_true", help="Run pipeline without GUI")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    sys.path.insert(0, str(project_root))

    if args.headless:
        from src.pipeline import SurveillancePipeline
        import time

        pipeline = SurveillancePipeline(args.config)
        pipeline.start()
        print("Pipeline running in headless mode. Press Ctrl+C to stop.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pipeline.stop()
            print("Stopped.")
    else:
        from src.gui_dashboard import run_dashboard

        run_dashboard(args.config)


if __name__ == "__main__":
    main()
