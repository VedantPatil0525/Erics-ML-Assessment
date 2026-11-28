"""Bounding-box and distance annotation rendering."""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import cv2
import numpy as np

from src.config import DEFAULT_DISPLAY_NAMES
from src.distance.estimator import DistanceEstimate

CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "cone": (20, 130, 255),       # Bright orange
    "barrier": (0, 200, 255),     # Amber/yellow
    "stop_sign": (50, 50, 240),   # Red
}


def format_detection_label(
    class_name: str,
    distance_m: float,
    display_names: Dict[str, str] | None = None,
) -> str:
    """Format label strictly per assessment spec: e.g. 'Cone, 1.5m' or 'Stop Sign, 3.2m'."""
    mapping = display_names or DEFAULT_DISPLAY_NAMES
    pretty = mapping.get(class_name, class_name.replace("_", " ").title())
    return f"{pretty}, {distance_m:.1f}m"


def annotate_detections(
    image: np.ndarray,
    estimates: Iterable[DistanceEstimate],
    display_names: Dict[str, str] | None = None,
) -> np.ndarray:
    """Draw bounding boxes and `<Class>, <X.X>m` labels on a copy of the input image."""
    canvas = image.copy()
    for est in estimates:
        x1, y1, x2, y2 = [int(round(v)) for v in est.bbox_xyxy]
        color = CLASS_COLORS_BGR.get(est.class_name, (0, 255, 0))
        label = format_detection_label(est.class_name, est.distance_m, display_names)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        lbl_y1 = max(0, y1 - th - baseline - 6)
        lbl_y2 = lbl_y1 + th + baseline + 6
        cv2.rectangle(canvas, (x1, lbl_y1), (x1 + tw + 8, lbl_y2), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, lbl_y2 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas
