"""Visualization and label formatting for detections and metric distances."""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import cv2
import numpy as np

from robotvision.geometry import DetectionRecord

CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "cone": (20, 130, 255),
    "barrier": (0, 200, 255),
    "stop_sign": (45, 45, 235),
}


def format_label(
    det: DetectionRecord,
    show_conf: bool = False,
) -> str:
    """Format label per spec: 'Cone, 1.5 m', 'Cone, ~1.5 m', or 'Cone, Distance N/A'."""
    name = det.display_name or det.class_name.replace("_", " ").title()
    if det.valid and det.distance_m is not None:
        prefix = "~" if det.is_approximate else ""
        dist_str = f"{prefix}{det.distance_m:.1f} m"
    else:
        dist_str = "Distance N/A"

    if show_conf:
        return f"{name} ({det.confidence:.2f}), {dist_str}"
    return f"{name}, {dist_str}"


def draw_annotations(
    image_bgr: np.ndarray,
    detections: Iterable[DetectionRecord],
    show_conf: bool = False,
    processing_fps: Optional[float] = None,
) -> np.ndarray:
    """Render bounding boxes, distance labels, and optional measured processing FPS."""
    canvas = image_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
        color = CLASS_COLORS_BGR.get(det.class_name, (0, 220, 0))
        label = format_label(det, show_conf=show_conf)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        ly1 = max(0, y1 - th - baseline - 6)
        ly2 = ly1 + th + baseline + 6
        cv2.rectangle(canvas, (x1, ly1), (x1 + tw + 8, ly2), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, ly2 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    if processing_fps is not None:
        fps_text = f"Processing FPS: {processing_fps:.1f}"
        cv2.rectangle(canvas, (10, 10), (260, 40), (20, 20, 24), -1)
        cv2.putText(
            canvas,
            fps_text,
            (18, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (80, 255, 120),
            2,
            cv2.LINE_AA,
        )
    return canvas
