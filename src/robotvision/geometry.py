"""Calibrated pinhole geometry, camera calibration, undistortion, and optional ground homography."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from robotvision.config import CameraCalibration, ObjectsCatalog


@dataclass
class DetectionRecord:
    """Shared structured detection + metric distance record."""

    class_id: int
    class_name: str
    display_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    distance_m: Optional[float] = None
    axial_depth_z_m: Optional[float] = None
    lateral_x_m: Optional[float] = None
    vertical_y_m: Optional[float] = None
    distance_min_m: Optional[float] = None
    distance_max_m: Optional[float] = None
    method: str = "pinhole_height"
    valid: bool = False
    validity_reason: str = "not_estimated"
    is_approximate: bool = True
    calibration_id: str = "uncalibrated"

    def to_json_dict(self) -> dict:
        """Return JSON-safe dict (all invalid numeric values are None -> JSON null)."""
        d = asdict(self)
        d["bbox_xyxy"] = [round(float(v), 2) for v in self.bbox_xyxy]
        d["confidence"] = round(float(self.confidence), 4)
        for k in (
            "distance_m",
            "axial_depth_z_m",
            "lateral_x_m",
            "vertical_y_m",
            "distance_min_m",
            "distance_max_m",
        ):
            val = d[k]
            if val is None or not math.isfinite(float(val)):
                d[k] = None
            else:
                d[k] = round(float(val), 3)
        return d


def scale_intrinsics(
    camera: CameraCalibration, target_width: int, target_height: int
) -> CameraCalibration:
    """Scale pinhole intrinsics when a frame has been resized from calibration resolution."""
    if camera.image_width <= 0 or camera.image_height <= 0:
        raise ValueError("Camera calibration dimensions must be positive.")
    sx = float(target_width) / float(camera.image_width)
    sy = float(target_height) / float(camera.image_height)
    return CameraCalibration(
        calibration_id=camera.calibration_id,
        calibrated=camera.calibrated,
        calibration_method=camera.calibration_method,
        image_width=int(target_width),
        image_height=int(target_height),
        fx=camera.fx * sx,
        fy=camera.fy * sy,
        cx=camera.cx * sx,
        cy=camera.cy * sy,
        dist_coeffs=list(camera.dist_coeffs),
        reprojection_rms_px=camera.reprojection_rms_px,
        camera_height_m=camera.camera_height_m,
        pitch_deg=camera.pitch_deg,
    )


def undistort_frame(
    image_bgr: np.ndarray, camera: CameraCalibration
) -> Tuple[np.ndarray, CameraCalibration]:
    """Undistort a frame when distortion coefficients are non-zero and return updated intrinsics."""
    h, w = image_bgr.shape[:2]
    cam = (
        scale_intrinsics(camera, w, h)
        if (w != camera.image_width or h != camera.image_height)
        else camera
    )
    if not any(abs(c) > 1e-8 for c in cam.dist_coeffs):
        return image_bgr, cam

    K = np.array([[cam.fx, 0.0, cam.cx], [0.0, cam.fy, cam.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array(cam.dist_coeffs, dtype=np.float64)
    new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha=0.0, newImgSize=(w, h))
    undist = cv2.undistort(image_bgr, K, dist, None, new_K)

    updated = CameraCalibration(
        calibration_id=cam.calibration_id,
        calibrated=cam.calibrated,
        calibration_method=cam.calibration_method,
        image_width=w,
        image_height=h,
        fx=float(new_K[0, 0]),
        fy=float(new_K[1, 1]),
        cx=float(new_K[0, 2]),
        cy=float(new_K[1, 2]),
        dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
        reprojection_rms_px=cam.reprojection_rms_px,
        camera_height_m=cam.camera_height_m,
        pitch_deg=cam.pitch_deg,
    )
    return undist, updated


def calibrate_from_chessboard(
    image_paths: Sequence[str | Path],
    board_cols: int,
    board_rows: int,
    square_size_m: float,
    calibration_id: str = "chessboard_calibrated",
    camera_height_m: float = 1.25,
    pitch_deg: float = 2.0,
) -> CameraCalibration:
    """Run OpenCV chessboard calibration across 10-20 diverse views."""
    pattern_size = (board_cols, board_rows)
    objp = np.zeros((board_rows * board_cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:board_cols, 0:board_rows].T.reshape(-1, 2) * float(square_size_m)

    objpoints: List[np.ndarray] = []
    imgpoints: List[np.ndarray] = []
    img_shape: Optional[Tuple[int, int]] = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_shape = (gray.shape[1], gray.shape[0])
        found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if found:
            refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            objpoints.append(objp)
            imgpoints.append(refined)

    if len(objpoints) < 3 or img_shape is None:
        raise ValueError(
            f"Insufficient valid chessboard views found ({len(objpoints)}). Need at least 3 (10-20 recommended)."
        )

    rms, mtx, dist, _, _ = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)
    return CameraCalibration(
        calibration_id=calibration_id,
        calibrated=True,
        calibration_method=f"opencv_chessboard_{len(objpoints)}views",
        image_width=img_shape[0],
        image_height=img_shape[1],
        fx=float(mtx[0, 0]),
        fy=float(mtx[1, 1]),
        cx=float(mtx[0, 2]),
        cy=float(mtx[1, 2]),
        dist_coeffs=[float(v) for v in dist.ravel().tolist()],
        reprojection_rms_px=float(rms),
        camera_height_m=camera_height_m,
        pitch_deg=pitch_deg,
    )


def calibrate_from_reference_measurements(
    measurements: Sequence[Tuple[float, float, float]],
    image_width: int,
    image_height: int,
    calibration_id: str = "reference_object_calibrated",
) -> CameraCalibration:
    """Estimate focal length fy = h_px * Z_m / H_m using robust median over measured trials."""
    if not measurements:
        raise ValueError("At least one (pixel_height, true_z_m, object_height_m) measurement required.")
    f_vals = [float(h_px) * float(z_m) / float(obj_h) for h_px, z_m, obj_h in measurements if obj_h > 0 and h_px > 0]
    if not f_vals:
        raise ValueError("Invalid reference measurements (must be positive).")
    fy_med = float(np.median(f_vals))
    return CameraCalibration(
        calibration_id=calibration_id,
        calibrated=True,
        calibration_method=f"reference_object_median_{len(f_vals)}samples",
        image_width=image_width,
        image_height=image_height,
        fx=fy_med,
        fy=fy_med,
        cx=image_width / 2.0,
        cy=image_height / 2.0,
        dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
        reprojection_rms_px=None,
    )


def estimate_distance(
    det: DetectionRecord,
    camera: CameraCalibration,
    objects: ObjectsCatalog,
    frame_shape: Tuple[int, int],
    method: str = "pinhole_height",
    min_box_px: float = 12.0,
    edge_margin_px: float = 2.0,
    strict_calibrated: bool = False,
) -> DetectionRecord:
    """Populate geometry-based distance fields and validity flags on a DetectionRecord."""
    img_h, img_w = int(frame_shape[0]), int(frame_shape[1])
    cam = (
        scale_intrinsics(camera, img_w, img_h)
        if (img_w != camera.image_width or img_h != camera.image_height)
        else camera
    )

    x1, y1, x2, y2 = [float(v) for v in det.bbox_xyxy]
    bw = x2 - x1
    bh = y2 - y1

    def _invalid(reason: str) -> DetectionRecord:
        det.distance_m = None
        det.axial_depth_z_m = None
        det.lateral_x_m = None
        det.vertical_y_m = None
        det.distance_min_m = None
        det.distance_max_m = None
        det.method = method
        det.valid = False
        det.validity_reason = reason
        det.calibration_id = cam.calibration_id
        det.is_approximate = True
        return det

    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or bw <= 0.0 or bh <= 0.0:
        return _invalid("invalid_box")

    if cam.fx <= 0.0 or cam.fy <= 0.0:
        return _invalid("invalid_intrinsics")

    if strict_calibrated and not cam.calibrated:
        return _invalid("uncalibrated")

    if bh < min_box_px or bw < min_box_px:
        return _invalid("too_small")

    # Vertical truncation severely biases apparent-height Z = fy * H / h
    if y1 <= edge_margin_px or y2 >= (img_h - edge_margin_px):
        return _invalid("truncated_edge")

    spec = objects.classes.get(det.class_name)
    if spec is None or spec.nominal_height_m <= 0.0:
        return _invalid("unknown_dimensions")

    det.display_name = spec.display_name
    u_c = 0.5 * (x1 + x2)
    v_c = 0.5 * (y1 + y2)

    if method == "ground_plane":
        if not spec.ground_contact:
            return _invalid("non_ground_object")
        pitch_rad = math.radians(cam.pitch_deg)
        ray_angle = math.atan2(y2 - cam.cy, cam.fy)
        total_down = pitch_rad + ray_angle
        if total_down <= 0.015:
            return _invalid("horizon_above")
        z_m = cam.camera_height_m / math.tan(total_down)
    elif method == "pinhole_height":
        z_m = (cam.fy * spec.nominal_height_m) / bh
    else:
        raise ValueError(f"Unsupported geometry method: {method}")

    x_m = (u_c - cam.cx) * z_m / cam.fx
    y_m = (v_c - cam.cy) * z_m / cam.fy
    r_m = math.sqrt(x_m * x_m + y_m * y_m + z_m * z_m)

    # Propagate min/max physical height interval if available
    d_min: Optional[float] = None
    d_max: Optional[float] = None
    if method == "pinhole_height" and spec.min_height_m and spec.max_height_m:
        z_low = (cam.fy * spec.min_height_m) / bh
        z_high = (cam.fy * spec.max_height_m) / bh
        scale_r = r_m / max(1e-6, z_m)
        d_min = z_low * scale_r
        d_max = z_high * scale_r

    det.distance_m = r_m
    det.axial_depth_z_m = z_m
    det.lateral_x_m = x_m
    det.vertical_y_m = y_m
    det.distance_min_m = d_min
    det.distance_max_m = d_max
    det.method = method
    det.valid = True
    det.validity_reason = "ok"
    det.is_approximate = (not cam.calibrated) or spec.assumed
    det.calibration_id = cam.calibration_id
    return det


def compute_bev_homography(
    src_ground_pts: Sequence[Tuple[float, float]],
    dst_metric_pts: Sequence[Tuple[float, float]],
    bev_size: Tuple[int, int] = (500, 700),
    x_range_m: Tuple[float, float] = (-8.0, 8.0),
    z_range_m: Tuple[float, float] = (0.0, 24.0),
) -> Tuple[np.ndarray, float, float]:
    """Compute planar homography from >=4 non-collinear image-to-ground metric correspondences."""
    if len(src_ground_pts) < 4 or len(src_ground_pts) != len(dst_metric_pts):
        raise ValueError("Require at least 4 matched non-collinear ground correspondences.")
    bev_w, bev_h = bev_size
    x_min, x_max = x_range_m
    z_min, z_max = z_range_m
    px_per_m_x = bev_w / (x_max - x_min)
    px_per_m_z = bev_h / (z_max - z_min)

    src = np.float32(src_ground_pts)
    dst = np.float32(
        [[(xm - x_min) * px_per_m_x, bev_h - (zm - z_min) * px_per_m_z] for xm, zm in dst_metric_pts]
    )
    H, _ = cv2.findHomography(src, dst)
    return H, px_per_m_x, px_per_m_z


def project_ground_detections_to_bev(
    image_bgr: np.ndarray,
    H: np.ndarray,
    detections: Iterable[DetectionRecord],
    bev_size: Tuple[int, int] = (500, 700),
) -> np.ndarray:
    """Warp road view to BEV and project ground-contact obstacles (excluding elevated stop_sign)."""
    bev = cv2.warpPerspective(image_bgr, H, bev_size, borderValue=(25, 25, 28))
    for det in detections:
        if det.class_name == "stop_sign":
            # Do not project elevated stop-sign faces onto ground plane
            continue
        x1, _, x2, y2 = det.bbox_xyxy
        pt = np.float32([[[0.5 * (x1 + x2), y2]]])
        mapped = cv2.perspectiveTransform(pt, H)[0, 0]
        bx, by = int(round(mapped[0])), int(round(mapped[1]))
        if 0 <= bx < bev_size[0] and 0 <= by < bev_size[1]:
            cv2.circle(bev, (bx, by), 7, (20, 160, 255), -1)
    return bev
