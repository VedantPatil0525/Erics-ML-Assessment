"""Extra Credit 2: Homography / Perspective Transform to Bird's-Eye View (BEV).

Derives the 3x3 planar homography matrix H mapping ground-plane image pixels (u, v, 1)^T
to a metric top-down Bird's-Eye View occupancy grid (X_bev, Y_bev, 1)^T using known
camera intrinsics K and mounting extrinsics (height H_cam, pitch theta).
"""

from __future__ import annotations

import math
from typing import Iterable, Tuple

import cv2
import numpy as np

from src.config import CameraConfig
from src.distance.estimator import DistanceEstimate
from src.distance.visualizer import CLASS_COLORS_BGR, format_detection_label


def compute_ground_homography(
    cfg: CameraConfig,
    bev_width_px: int = 500,
    bev_height_px: int = 700,
    x_range_m: Tuple[float, float] = (-8.0, 8.0),
    z_range_m: Tuple[float, float] = (1.5, 24.0),
) -> Tuple[np.ndarray, float, float]:
    """Compute perspective transform H mapping front-camera pixels -> BEV metric canvas.

    Uses 4 ground-plane world points `(X_m, 0, Z_m)` projected through the camera matrix
    into image pixels `(u, v)` and mapped to BEV image pixels `(px_x, px_y)`.
    """
    pitch = math.radians(cfg.pitch_deg)
    x_min, x_max = x_range_m
    z_min, z_max = z_range_m

    px_per_m_x = bev_width_px / (x_max - x_min)
    px_per_m_z = bev_height_px / (z_max - z_min)

    def _world_to_img(xw: float, zw: float) -> Tuple[float, float]:
        yc = cfg.camera_height_m * math.cos(pitch) - zw * math.sin(pitch)
        zc = cfg.camera_height_m * math.sin(pitch) + zw * math.cos(pitch)
        u = cfg.cx + cfg.fx * (xw / max(0.2, zc))
        v = cfg.cy + cfg.fy * (yc / max(0.2, zc))
        return u, v

    def _world_to_bev(xw: float, zw: float) -> Tuple[float, float]:
        bx = (xw - x_min) * px_per_m_x
        by = bev_height_px - (zw - z_min) * px_per_m_z
        return bx, by

    ground_corners = [(-3.0, 4.0), (3.0, 4.0), (5.0, 18.0), (-5.0, 18.0)]
    src_pts = np.float32([_world_to_img(x, z) for x, z in ground_corners])
    dst_pts = np.float32([_world_to_bev(x, z) for x, z in ground_corners])

    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return H, px_per_m_x, px_per_m_z


class BirdEyeViewMapper:
    """Warp road imagery to top-down Bird's-Eye View and plot detected obstacles."""

    def __init__(
        self,
        cfg: CameraConfig,
        bev_size: Tuple[int, int] = (500, 700),
        x_range_m: Tuple[float, float] = (-8.0, 8.0),
        z_range_m: Tuple[float, float] = (1.5, 24.0),
    ) -> None:
        self.cfg = cfg
        self.bev_w, self.bev_h = bev_size
        self.x_range_m = x_range_m
        self.z_range_m = z_range_m
        self.H, self.px_per_m_x, self.px_per_m_z = compute_ground_homography(
            cfg, self.bev_w, self.bev_h, x_range_m, z_range_m
        )

    def warp_to_bev(
        self,
        image_bgr: np.ndarray,
        estimates: Iterable[DistanceEstimate] = (),
    ) -> np.ndarray:
        """Warp camera frame into BEV and overlay grid lines + robot + detected obstacles."""
        bev = cv2.warpPerspective(
            image_bgr,
            self.H,
            (self.bev_w, self.bev_h),
            flags=cv2.INTER_LINEAR,
            borderValue=(25, 25, 28),
        )

        # Draw metric distance rings / horizontal range lines every 5 meters
        x_min, x_max = self.x_range_m
        z_min, z_max = self.z_range_m
        for z_m in range(5, int(z_max) + 1, 5):
            y_px = int(round(self.bev_h - (z_m - z_min) * self.px_per_m_z))
            if 0 <= y_px < self.bev_h:
                cv2.line(bev, (0, y_px), (self.bev_w, y_px), (95, 95, 105), 1, cv2.LINE_AA)
                cv2.putText(
                    bev,
                    f"{z_m}m",
                    (8, max(14, y_px - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (200, 200, 210),
                    1,
                    cv2.LINE_AA,
                )

        # Draw ego robot marker at bottom center (X=0)
        ego_x = int(round((0.0 - x_min) * self.px_per_m_x))
        ego_y = self.bev_h - 14
        cv2.circle(bev, (ego_x, ego_y), 9, (60, 230, 90), -1)
        cv2.putText(
            bev, "ROBOT", (ego_x + 12, ego_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 255, 160), 1
        )

        # Project each detected object using its estimated (lateral_x_m, depth_z_m)
        for est in estimates:
            bx = int(round((est.lateral_x_m - x_min) * self.px_per_m_x))
            by = int(round(self.bev_h - (est.depth_z_m - z_min) * self.px_per_m_z))
            if 0 <= bx < self.bev_w and 0 <= by < self.bev_h:
                color = CLASS_COLORS_BGR.get(est.class_name, (0, 255, 0))
                cv2.circle(bev, (bx, by), 8, color, -1, cv2.LINE_AA)
                cv2.circle(bev, (bx, by), 10, (255, 255, 255), 1, cv2.LINE_AA)
                lbl = format_detection_label(est.class_name, est.distance_m, self.cfg.display_names)
                cv2.putText(
                    bev, lbl, (bx + 10, by + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA
                )
        return bev
