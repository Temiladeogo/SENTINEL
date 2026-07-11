"""Basic unit tests for surveillance models and detectors."""

import time
import unittest

import numpy as np

from src.anomaly_engine import LineCrossingDetector, LoiteringDetector, SuddenMovementDetector
from src.models import AnomalyEvent, AnomalyType, Track


class TestModels(unittest.TestCase):
    def test_anomaly_event_creation(self):
        event = AnomalyEvent.create(AnomalyType.LOITERING, "cam_01", track_id=5)
        self.assertEqual(event.camera_id, "cam_01")
        self.assertEqual(event.track_id, 5)
        self.assertIsNotNone(event.anomaly_id)


class TestLoiteringDetector(unittest.TestCase):
    def test_no_loitering_outside_zone(self):
        detector = LoiteringDetector(threshold_seconds=1.0)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        tracks = [Track(track_id=1, bbox=(10, 10, 50, 50))]
        events = detector.update("cam_01", frame, tracks, time.time())
        self.assertEqual(len(events), 0)


class TestLineCrossingDetector(unittest.TestCase):
    def test_line_crossing_triggers(self):
        detector = LineCrossingDetector({"cam_01": [[100, 300], [540, 300]]})
        t1 = Track(track_id=1, bbox=(200, 200, 240, 280))
        detector.update("cam_01", [t1])
        t2 = Track(track_id=1, bbox=(400, 320, 440, 400))
        events = detector.update("cam_01", [t2])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].anomaly_type, AnomalyType.LINE_CROSSING)


if __name__ == "__main__":
    unittest.main()
