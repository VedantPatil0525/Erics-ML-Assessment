"""Extra Credit 1: Epipolar Geometry & Stereo Disparity-Depth Estimation.

Derives and demonstrates the canonical rectified stereo disparity-depth relation:
    Z = (f * B) / d
where:
    - f: camera focal length in pixels
    - B: baseline distance between left and right optical centers (meters)
    - d = x_L - x_R: horizontal pixel disparity (> 0)

Also computes the Fundamental matrix F from matched ORB/SIFT keypoints across two views,
draws epipolar lines (l' = F x) on the right image, and estimates dense stereo disparity
via Semi-Global Block Matching (StereoSGBM).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np


def derive_disparity_depth(focal_px: float, baseline_m: float, disparity_px: np.ndarray | float) -> np.ndarray | float:
    """Compute depth Z = (f * B) / d from rectified stereo disparity."""
    if isinstance(disparity_px, (int, float)):
        if disparity_px <= 1e-6:
            return float("inf")
        return (focal_px * baseline_m) / float(disparity_px)
    safe_d = np.where(disparity_px > 0.5, disparity_px, np.nan)
    return (focal_px * baseline_m) / safe_d


@dataclass
class EpipolarResult:
    """Outputs of stereo epipolar matching and disparity depth estimation."""

    fundamental_matrix: np.ndarray
    num_inliers: int
    epipolar_vis: np.ndarray
    depth_vis: np.ndarray
    median_depth_map_m: np.ndarray


class StereoEpipolarEstimator:
    """Compute epipolar geometry and stereo SGBM depth from a stereo/two-view pair."""

    def __init__(self, focal_px: float, baseline_m: float, num_disparities: int = 96, block_size: int = 7) -> None:
        self.focal_px = focal_px
        self.baseline_m = baseline_m
        # StereoSGBM requires numDisparities divisible by 16
        self.num_disparities = max(16, (num_disparities // 16) * 16)
        self.block_size = block_size

    def estimate_fundamental_and_epilines(
        self, left_bgr: np.ndarray, right_bgr: np.ndarray, max_lines: int = 20
    ) -> Tuple[np.ndarray, int, np.ndarray]:
        """Find ORB correspondences, estimate Fundamental Matrix F via RANSAC, and draw epilines."""
        gray_l = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)

        orb = cv2.ORB_create(nfeatures=1500)
        kp1, des1 = orb.detectAndCompute(gray_l, None)
        kp2, des2 = orb.detectAndCompute(gray_r, None)

        if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
            side_by_side = np.hstack([left_bgr, right_bgr])
            return np.eye(3), 0, side_by_side

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(matcher.match(des1, des2), key=lambda m: m.distance)
        good = matches[: min(200, len(matches))]

        pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good])

        F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.5, 0.99)
        if F is None or mask is None:
            return np.eye(3), 0, np.hstack([left_bgr, right_bgr])

        inliers = mask.ravel() == 1
        pts1_in = pts1[inliers]
        pts2_in = pts2[inliers]

        vis_l = left_bgr.copy()
        vis_r = right_bgr.copy()
        h, w = vis_l.shape[:2]

        # Compute epipolar lines in right image for points in left image
        if len(pts1_in) > 0:
            sel = np.linspace(0, len(pts1_in) - 1, min(max_lines, len(pts1_in)), dtype=int)
            lines_r = cv2.computeCorrespondEpilines(pts1_in[sel].reshape(-1, 1, 2), 1, F).reshape(-1, 3)
            rng = np.random.default_rng(42)
            for pt_l, pt_r, line in zip(pts1_in[sel], pts2_in[sel], lines_r):
                color = tuple(int(c) for c in rng.integers(40, 255, size=3))
                a, b, c = line
                if abs(b) > 1e-6:
                    x0, y0 = 0, int(-c / b)
                    x1, y1 = w, int(-(c + a * w) / b)
                    cv2.line(vis_r, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
                cv2.circle(vis_l, (int(pt_l[0]), int(pt_l[1])), 5, color, -1)
                cv2.circle(vis_r, (int(pt_r[0]), int(pt_r[1])), 5, color, -1)

        return F, int(np.sum(inliers)), np.hstack([vis_l, vis_r])

    def compute_disparity_depth(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute dense disparity map and convert to metric depth Z = (f * B) / d."""
        gray_l = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)

        sgbm = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=self.num_disparities,
            blockSize=self.block_size,
            P1=8 * 3 * self.block_size ** 2,
            P2=32 * 3 * self.block_size ** 2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
        )
        disp = sgbm.compute(gray_l, gray_r).astype(np.float32) / 16.0
        depth_m = derive_disparity_depth(self.focal_px, self.baseline_m, disp)

        # Colorized disparity/depth heatmap
        disp_norm = np.clip(disp / max(1.0, float(self.num_disparities)), 0.0, 1.0)
        disp_u8 = (disp_norm * 255).astype(np.uint8)
        depth_vis = cv2.applyColorMap(disp_u8, cv2.COLORMAP_TURBO)
        depth_vis[disp <= 0.5] = (20, 20, 20)
        return depth_m, depth_vis

    def run(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> EpipolarResult:
        """Run full epipolar + disparity depth estimation pipeline."""
        F, inliers, epi_vis = self.estimate_fundamental_and_epilines(left_bgr, right_bgr)
        depth_m, depth_vis = self.compute_disparity_depth(left_bgr, right_bgr)
        return EpipolarResult(
            fundamental_matrix=F,
            num_inliers=inliers,
            epipolar_vis=epi_vis,
            depth_vis=depth_vis,
            median_depth_map_m=depth_m,
        )

    @staticmethod
    def sample_box_depth(depth_map_m: np.ndarray, bbox_xyxy: Tuple[float, float, float, float]) -> float:
        """Sample robust median depth inside the central 50% of a bounding box."""
        x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
        dx = max(1, (x2 - x1) // 4)
        dy = max(1, (y2 - y1) // 4)
        patch = depth_map_m[max(0, y1 + dy) : max(1, y2 - dy), max(0, x1 + dx) : max(1, x2 - dx)]
        valid = patch[np.isfinite(patch) & (patch > 0.2) & (patch < 80.0)]
        return float(np.median(valid)) if valid.size > 0 else float("nan")
