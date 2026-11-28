"""Transfer learning object detection and unified inference interface."""

from __future__ import annotations

from .predictor import Detection, UnifiedDetector
from .trainer import TrainingResult, train_detector

__all__ = [
    "Detection",
    "UnifiedDetector",
    "TrainingResult",
    "train_detector",
]
