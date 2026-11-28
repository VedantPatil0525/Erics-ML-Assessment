"""Extra Credit 3: Optical Flow for Tracking Moving Cones Across Frames.

Combines:
1. Sparse Pyramidal Lucas-Kanade (cv2.calcOpticalFlowPyrLK) seeded on Shi-Tomasi keypoints
   inside detected `cone` bounding boxes to track individual cone trajectories & pixel velocities.
2. Dense Farneback Optical Flow (cv2.calcOpticalFlowFarneback) inside cone regions to measure
   mean horizontal/vertical motion vectors across consecutive frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.detection.predictor import Detection


@dataclass
class TrackedConeMotion:
    """Frame-to-frame motion summary for a single detected cone."""

    cone_index: int
    center_xy: Tuple[float, float]
    velocity_px_per_frame: Tuple[float, float]
    speed_px_per_frame: float
    num_lk_points: int


class ConeOpticalFlowTracker:
    """Track moving cones across consecutive video frames using LK + Farneback optical flow."""

    def __init__(self, max_match_dist_px: float = 160.0) -> None:
        self._prev_gray: np.ndarray | None = None
        self._trajectories: Dict[int, List[Tuple[int, int]]] = {}
        self._last_centers: Dict[int, Tuple[float, float]] = {}
        self._next_track_id: int = 0
        self.max_match_dist_px = max_match_dist_px

    def reset(self) -> None:
        self._prev_gray = None
        self._trajectories.clear()
        self._last_centers.clear()
        self._next_track_id = 0

    def _assign_track_ids(self, detections: List[Detection]) -> List[int]:
        """Match current detections to existing cone tracks by nearest center."""
        assigned: List[int] = [-1] * len(detections)
        used_tracks = set()
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det.bbox_xyxy
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            best_tid = -1
            best_dist = self.max_match_dist_px
            for tid, (px, py) in self._last_centers.items():
                if tid in used_tracks:
                    continue
                dist = float(np.hypot(cx - px, cy - py))
                if dist < best_dist:
                    best_dist = dist
                    best_tid = tid
            if best_tid == -1:
                best_tid = self._next_track_id
                self._next_track_id += 1
            used_tracks.add(best_tid)
            assigned[i] = best_tid
            self._last_centers[best_tid] = (cx, cy)
        return assigned

    def update(
        self,
        frame_bgr: np.ndarray,
        cone_detections: List[Detection],
    ) -> Tuple[np.ndarray, List[TrackedConeMotion]]:
        """Process next frame and return annotated motion visualization + per-cone velocities."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        vis = frame_bgr.copy()
        motions: List[TrackedConeMotion] = []
        track_ids = self._assign_track_ids(cone_detections)

        if self._prev_gray is None:
            self._prev_gray = gray
            for tid, det in zip(track_ids, cone_detections):
                x1, y1, x2, y2 = det.bbox_xyxy
                cx, cy = int(0.5 * (x1 + x2)), int(0.5 * (y1 + y2))
                self._trajectories[tid] = [(cx, cy)]
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (20, 130, 255), 2)
            return vis, motions

        # Dense Farneback flow once per frame pair
        dense_flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )

        h, w = gray.shape[:2]
        for tid, det in zip(track_ids, cone_detections):
            x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if (x2 - x1) < 4 or (y2 - y1) < 4:
                continue

            # Sparse LK inside cone bounding box in previous frame
            roi_mask = np.zeros_like(self._prev_gray)
            pad_x = max(4, (x2 - x1) // 2)
            pad_y = max(4, (y2 - y1) // 2)
            roi_mask[max(0, y1 - pad_y) : min(h, y2 + pad_y), max(0, x1 - pad_x) : min(w, x2 + pad_x)] = 255

            p0 = cv2.goodFeaturesToTrack(
                self._prev_gray, mask=roi_mask, maxCorners=25, qualityLevel=0.05, minDistance=3
            )
            lk_vx, lk_vy, lk_count = 0.0, 0.0, 0
            if p0 is not None and len(p0) > 0:
                p1, status, _ = cv2.calcOpticalFlowPyrLK(
                    self._prev_gray, gray, p0, None, winSize=(21, 21), maxLevel=3
                )
                if p1 is not None and status is not None:
                    good_new = p1[status == 1]
                    good_old = p0[status == 1]
                    if len(good_new) > 0:
                        disp = good_new - good_old
                        lk_vx = float(np.median(disp[:, 0]))
                        lk_vy = float(np.median(disp[:, 1]))
                        lk_count = len(good_new)

            # Fallback / blend with Farneback median inside current box
            box_flow = dense_flow[y1:y2, x1:x2]
            fb_vx = float(np.median(box_flow[..., 0]))
            fb_vy = float(np.median(box_flow[..., 1]))

            vx = 0.65 * lk_vx + 0.35 * fb_vx if lk_count >= 2 else fb_vx
            vy = 0.65 * lk_vy + 0.35 * fb_vy if lk_count >= 2 else fb_vy
            speed = float(np.hypot(vx, vy))

            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            traj = self._trajectories.setdefault(tid, [])
            traj.append((int(round(cx)), int(round(cy))))
            if len(traj) > 20:
                traj.pop(0)

            # Draw bounding box, trajectory trail, and velocity arrow
            cv2.rectangle(vis, (x1, y1), (x2, y2), (20, 130, 255), 2)
            for k in range(1, len(traj)):
                cv2.line(vis, traj[k - 1], traj[k], (0, 255, 255), 2, cv2.LINE_AA)
            end_pt = (int(round(cx + vx * 3.0)), int(round(cy + vy * 3.0)))
            cv2.arrowedLine(vis, (int(round(cx)), int(round(cy))), end_pt, (50, 255, 50), 2, tipLength=0.35)
            cv2.putText(
                vis,
                f"Cone#{tid} v=({vx:+.1f},{vy:+.1f})",
                (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (50, 255, 120),
                2,
                cv2.LINE_AA,
            )

            motions.append(
                TrackedConeMotion(
                    cone_index=tid,
                    center_xy=(cx, cy),
                    velocity_px_per_frame=(vx, vy),
                    speed_px_per_frame=speed,
                    num_lk_points=lk_count,
                )
            )

        self._prev_gray = gray
        return vis, motions
