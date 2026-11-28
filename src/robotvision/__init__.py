"""robotvision: Object detection, calibrated metric distance estimation, and edge optimization."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault(
    "YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[2] / ".ultralytics")
)

CLASS_NAMES = ("cone", "barrier", "stop_sign")
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}

__all__ = ["CLASS_NAMES", "CLASS_TO_ID", "ID_TO_CLASS"]
