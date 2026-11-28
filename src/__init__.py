"""Robotics Navigation Perception Assessment package."""

import os
from pathlib import Path

os.environ.setdefault(
    "YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent.parent / ".ultralytics")
)

