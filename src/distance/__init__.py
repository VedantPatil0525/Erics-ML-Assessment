"""Geometric distance estimation and bounding-box annotation helpers."""

from __future__ import annotations

from .estimator import DistanceEstimate, DistanceEstimator
from .visualizer import annotate_detections, format_detection_label

__all__ = [
    "DistanceEstimate",
    "DistanceEstimator",
    "annotate_detections",
    "format_detection_label",
]
