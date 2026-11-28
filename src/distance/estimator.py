"""Geometric distance estimation from monocular camera detections.

Implements two complementary physics/geometry models:
1. Pinhole Apparent-Height Model:
   Z_height = (f_y * H_real) / h_px
   using known physical heights for cones (0.70 m), barriers (0.85 m), and stop signs (0.75 m).
2. Ground-Plane Ray Intersection Model:
   Uses camera mounting height (H_cam) and downward pitch (theta) to intersect the ray
   through the bounding box bottom-center (u_c, v_bot) with the ground plane Y = 0:
   Z_ground = H_cam / tan(theta + atan((v_bot - c_y) / f_y))
3. Radial distance combines forward depth Z and lateral offset X = Z * (u_c - c_x) / f_x:
   D = sqrt(X^2 + Z^2)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.config import CameraConfig


@dataclass
class DistanceEstimate:
    """Estimated 3D position and distance for a single 2D detection."""

    class_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    distance_m: float
    depth_z_m: float
    lateral_x_m: float
    depth_height_model_m: float
    depth_ground_model_m: Optional[float]


class DistanceEstimator:
    """Estimate object distance from camera intrinsics and mounting geometry."""

    def __init__(self, camera_config: CameraConfig, method: str = "hybrid") -> None:
        """Initialize estimator.

        Args:
            camera_config: Calibrated camera intrinsics, height, pitch, and class dimensions.
            method: One of `'height'` (pinhole vertical size), `'ground'` (ground-plane ray),
                or `'hybrid'` (height-based for elevated stop signs, weighted blend for ground objects).
        """
        if method not in {"height", "ground", "hybrid"}:
            raise ValueError(f"Unsupported distance estimation method: {method}")
        self.cfg = camera_config
        self.method = method

    def estimate_depth_from_height(self, class_name: str, bbox_height_px: float) -> float:
        """Compute forward depth Z (meters) using pinhole projection Z = (fy * H_real) / h_px."""
        dims = self.cfg.object_dimensions.get(class_name)
        if dims is None:
            raise KeyError(f"Missing real-world dimensions for class '{class_name}'")
        safe_h = max(1.0, float(bbox_height_px))
        return (self.cfg.fy * dims.height) / safe_h

    def estimate_depth_from_ground_plane(self, v_bottom_px: float) -> Optional[float]:
        """Intersect bottom-center pixel ray with ground plane Y=0."""
        pitch_rad = math.radians(self.cfg.pitch_deg)
        ray_angle = math.atan2(float(v_bottom_px) - self.cfg.cy, self.cfg.fy)
        total_down_angle = pitch_rad + ray_angle
        if total_down_angle <= 0.015:
            # Ray points above or nearly parallel to the horizon
            return None
        return self.cfg.camera_height_m / math.tan(total_down_angle)

    def estimate_object(
        self,
        class_name: str,
        confidence: float,
        bbox_xyxy: Tuple[float, float, float, float],
    ) -> DistanceEstimate:
        """Estimate distance and 3D offset for one bounding box."""
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        u_center = 0.5 * (x1 + x2)
        h_px = max(1.0, y2 - y1)

        z_height = self.estimate_depth_from_height(class_name, h_px)
        z_ground = self.estimate_depth_from_ground_plane(y2)

        if self.method == "height" or z_ground is None:
            z_est = z_height
        elif self.method == "ground":
            z_est = z_ground
        else:
            # Stop signs are elevated on poles, so ground-plane contact at bbox bottom doesn't apply
            if class_name == "stop_sign":
                z_est = z_height
            else:
                # Ground objects (cones, barriers): blend pinhole height & ground-plane ray
                z_est = 0.65 * z_height + 0.35 * z_ground

        x_lat = z_est * (u_center - self.cfg.cx) / self.cfg.fx
        radial_d = math.hypot(x_lat, z_est)

        return DistanceEstimate(
            class_name=class_name,
            confidence=float(confidence),
            bbox_xyxy=(x1, y1, x2, y2),
            distance_m=radial_d,
            depth_z_m=z_est,
            lateral_x_m=x_lat,
            depth_height_model_m=z_height,
            depth_ground_model_m=z_ground,
        )

    def estimate_batch(self, detections: List[dict]) -> List[DistanceEstimate]:
        """Estimate distances for a list of detection dicts (`class_name`, `confidence`, `bbox_xyxy`)."""
        return [
            self.estimate_object(
                class_name=d["class_name"],
                confidence=d["confidence"],
                bbox_xyxy=tuple(d["bbox_xyxy"]),
            )
            for d in detections
        ]


def evaluate_distance_accuracy(
    predictions: List[DistanceEstimate],
    ground_truth: List[dict],
    iou_threshold: float = 0.3,
) -> Dict[str, float]:
    """Match predicted boxes with ground truth via IoU and compute MAE/RMSE/MRE."""
    def _iou(b1: Tuple[float, float, float, float], b2: List[float]) -> float:
        ix1 = max(b1[0], b2[0])
        iy1 = max(b1[1], b2[1])
        ix2 = min(b1[2], b2[2])
        iy2 = min(b1[3], b2[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
        a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
        union = a1 + a2 - inter
        return inter / union if union > 0 else 0.0

    abs_errors: List[float] = []
    rel_errors: List[float] = []
    sq_errors: List[float] = []

    used_gt = set()
    for pred in predictions:
        best_iou = 0.0
        best_idx = -1
        for idx, gt in enumerate(ground_truth):
            if idx in used_gt or gt["class_name"] != pred.class_name:
                continue
            iou = _iou(pred.bbox_xyxy, gt["bbox_xyxy"])
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0 and best_iou >= iou_threshold:
            used_gt.add(best_idx)
            true_d = float(ground_truth[best_idx]["true_distance_m"])
            err = abs(pred.distance_m - true_d)
            abs_errors.append(err)
            sq_errors.append(err * err)
            rel_errors.append((err / max(0.1, true_d)) * 100.0)

    if not abs_errors:
        return {"matched": 0, "mae_m": float("nan"), "rmse_m": float("nan"), "mean_rel_err_pct": float("nan")}

    return {
        "matched": len(abs_errors),
        "mae_m": sum(abs_errors) / len(abs_errors),
        "rmse_m": math.sqrt(sum(sq_errors) / len(sq_errors)),
        "mean_rel_err_pct": sum(rel_errors) / len(rel_errors),
    }
