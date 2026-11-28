"""Synthetic perspective-projected robotics road scene generator.

Generates 1280x720 (or configurable resolution) driving/navigation scenes containing
traffic cones, construction barriers, and stop signs projected strictly from 3D world
coordinates using known camera intrinsics and mounting extrinsics.

Why this exists alongside BDD100K:
1. BDD100K 10-class 2D detection lacks dedicated `cone` and `barrier` bounding boxes and
   groups all signs into `traffic sign`.
2. Ground-truth 3D positions `(X, Y, Z)` allow exact evaluation of geometric distance
   estimation error, stereo epipolar disparity, bird's-eye view homography, and
   frame-to-frame optical flow without external dataset download blockers.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from src.config import CLASS_NAMES, CLASS_TO_ID, CameraConfig


def _draw_road_background(
    rng: np.random.Generator, width: int, height: int, horizon_y: int
) -> np.ndarray:
    """Render a sky, distant trees/buildings, asphalt road, and lane markings."""
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # Sky gradient (BGR)
    sky_top = rng.integers(175, 235, size=3).astype(np.float32)
    sky_bot = np.array([235, 225, 210], dtype=np.float32)
    for y in range(horizon_y):
        t = y / max(1, horizon_y)
        img[y, :] = np.clip(sky_top * (1 - t) + sky_bot * t, 0, 255).astype(np.uint8)

    # Sidewalk / shoulder grass strip below horizon
    shoulder_color = rng.integers(60, 105, size=3, dtype=np.uint8)
    img[horizon_y:, :] = shoulder_color

    # Perspective asphalt road trapezoid
    road_top_half = int(width * 0.08)
    road_bot_half = int(width * 0.56)
    road_poly = np.array(
        [
            [width // 2 - road_top_half, horizon_y],
            [width // 2 + road_top_half, horizon_y],
            [width // 2 + road_bot_half, height],
            [width // 2 - road_bot_half, height],
        ],
        dtype=np.int32,
    )
    asphalt_val = int(rng.integers(58, 86))
    cv2.fillConvexPoly(img, road_poly, (asphalt_val, asphalt_val, asphalt_val + 2))

    # Subtle asphalt texture
    noise = rng.integers(-8, 9, size=(height - horizon_y, width, 1), dtype=np.int16)
    road_slice = img[horizon_y:, :].astype(np.int16) + noise
    img[horizon_y:, :] = np.clip(road_slice, 0, 255).astype(np.uint8)

    # White lane edge lines
    cv2.line(
        img,
        (width // 2 - road_top_half + 4, horizon_y),
        (width // 2 - road_bot_half + 30, height),
        (230, 230, 230),
        thickness=3,
        lineType=cv2.LINE_AA,
    )
    cv2.line(
        img,
        (width // 2 + road_top_half - 4, horizon_y),
        (width // 2 + road_bot_half - 30, height),
        (230, 230, 230),
        thickness=3,
        lineType=cv2.LINE_AA,
    )

    # Dashed yellow center line
    num_dashes = 8
    for i in range(num_dashes):
        t0 = (i / num_dashes) ** 1.6
        t1 = ((i + 0.45) / num_dashes) ** 1.6
        y0 = int(horizon_y + t0 * (height - horizon_y))
        y1 = int(horizon_y + t1 * (height - horizon_y))
        thick = max(1, int(1 + 4 * t1))
        cv2.line(img, (width // 2, y0), (width // 2, y1), (45, 200, 240), thick, cv2.LINE_AA)

    # Simple distant horizon trees/buildings for realistic feature points
    for x in range(20, width - 20, int(rng.integers(55, 110))):
        if abs(x - width // 2) < road_top_half + 25:
            continue
        bh = int(rng.integers(25, 70))
        bw = int(rng.integers(30, 65))
        color = tuple(int(c) for c in rng.integers(55, 115, size=3))
        cv2.rectangle(img, (x, horizon_y - bh), (x + bw, horizon_y), color, -1)

    return img


def project_ground_object(
    cfg: CameraConfig, x_world: float, z_world: float, obj_height_m: float, obj_width_m: float
) -> Tuple[int, int, int, int]:
    """Project a 3D upright object resting on the ground (Y_ground=0) to 2D pixel box.

    Camera coordinate convention:
    - Camera optical center is at height `H_cam` above ground, tilted downward by `pitch_deg`.
    - `x_world` is lateral offset (right > 0), `z_world` is forward ground distance (> 0).
    """
    pitch = math.radians(cfg.pitch_deg)
    # Transform ground base (x_world, y_up=0, z_world) into camera coords (Xc, Yc_down, Zc)
    # In world coords relative to camera: X = x_world, Y_down = H_cam, Z = z_world
    y_cam_base = cfg.camera_height_m * math.cos(pitch) - z_world * math.sin(pitch)
    z_cam_base = cfg.camera_height_m * math.sin(pitch) + z_world * math.cos(pitch)

    # Top of object is at Y_down = H_cam - obj_height_m
    y_top_rel = cfg.camera_height_m - obj_height_m
    y_cam_top = y_top_rel * math.cos(pitch) - z_world * math.sin(pitch)
    z_cam_top = y_top_rel * math.sin(pitch) + z_world * math.cos(pitch)

    u_center = cfg.cx + cfg.fx * (x_world / max(0.2, z_cam_base))
    v_bot = cfg.cy + cfg.fy * (y_cam_base / max(0.2, z_cam_base))
    v_top = cfg.cy + cfg.fy * (y_cam_top / max(0.2, z_cam_top))

    px_h = max(8.0, v_bot - v_top)
    px_w = max(6.0, cfg.fx * (obj_width_m / max(0.2, z_cam_base)))

    x1 = int(round(u_center - px_w / 2.0))
    x2 = int(round(u_center + px_w / 2.0))
    y1 = int(round(v_top))
    y2 = int(round(v_bot))
    return x1, y1, x2, y2


def _draw_cone(img: np.ndarray, box: Tuple[int, int, int, int]) -> None:
    """Draw a high-visibility orange traffic cone with reflective white collar."""
    x1, y1, x2, y2 = box
    w, h = max(4, x2 - x1), max(6, y2 - y1)
    cx = (x1 + x2) // 2

    # Dark ground shadow
    cv2.ellipse(img, (cx + w // 6, y2), (w // 2, max(2, h // 12)), 0, 0, 360, (35, 35, 35), -1)

    # Base plate
    base_top = y2 - max(2, int(0.12 * h))
    cv2.rectangle(img, (x1, base_top), (x2, y2), (25, 65, 210), -1)

    # Cone body (truncated triangle)
    top_half = max(1, int(0.14 * w))
    body_half = max(2, int(0.38 * w))
    pts = np.array(
        [
            [cx - top_half, y1],
            [cx + top_half, y1],
            [cx + body_half, base_top],
            [cx - body_half, base_top],
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(img, pts, (30, 105, 250))

    # Reflective white band
    band_y1 = y1 + int(0.32 * h)
    band_y2 = y1 + int(0.55 * h)
    t1 = 0.32
    t2 = 0.55
    hw1 = int(top_half * (1 - t1) + body_half * t1)
    hw2 = int(top_half * (1 - t2) + body_half * t2)
    band = np.array(
        [[cx - hw1, band_y1], [cx + hw1, band_y1], [cx + hw2, band_y2], [cx - hw2, band_y2]],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(img, band, (240, 245, 248))
    cv2.polylines(img, [pts], True, (15, 55, 160), 1, cv2.LINE_AA)


def _draw_barrier(img: np.ndarray, box: Tuple[int, int, int, int]) -> None:
    """Draw an orange/white or yellow/black construction road barrier."""
    x1, y1, x2, y2 = box
    w, h = max(8, x2 - x1), max(6, y2 - y1)

    # Legs
    leg_w = max(2, int(0.08 * w))
    leg_top = y1 + int(0.65 * h)
    cv2.rectangle(img, (x1 + leg_w, leg_top), (x1 + 2 * leg_w, y2), (55, 55, 60), -1)
    cv2.rectangle(img, (x2 - 2 * leg_w, leg_top), (x2 - leg_w, y2), (55, 55, 60), -1)

    # Main top & bottom boards
    board1_y2 = y1 + int(0.36 * h)
    board2_y1 = y1 + int(0.42 * h)
    board2_y2 = y1 + int(0.72 * h)
    for by1, by2 in ((y1, board1_y2), (board2_y1, board2_y2)):
        cv2.rectangle(img, (x1, by1), (x2, by2), (25, 115, 245), -1)
        # Alternating white hazard stripes
        num_stripes = 5
        sw = max(2, w // num_stripes)
        for i in range(0, num_stripes, 2):
            sx1 = x1 + i * sw
            sx2 = min(x2, sx1 + sw)
            cv2.rectangle(img, (sx1, by1), (sx2, by2), (242, 242, 242), -1)
        cv2.rectangle(img, (x1, by1), (x2, by2), (30, 30, 35), 1)


def _draw_stop_sign(img: np.ndarray, box: Tuple[int, int, int, int]) -> None:
    """Draw a red octagonal stop sign (with pole below if space permits)."""
    x1, y1, x2, y2 = box
    w, h = max(8, x2 - x1), max(8, y2 - y1)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

    # Supporting metallic pole extending downward slightly
    pole_w = max(2, w // 12)
    cv2.rectangle(
        img,
        (cx - pole_w // 2, y2 - 2),
        (cx + max(1, pole_w // 2), min(img.shape[0] - 1, y2 + h // 2)),
        (145, 148, 152),
        -1,
    )

    # Octagon vertices
    rx, ry = w / 2.0, h / 2.0
    angles = [math.radians(22.5 + 45 * k) for k in range(8)]
    oct_pts = np.array(
        [[int(round(cx + rx * math.cos(a))), int(round(cy + ry * math.sin(a)))] for a in angles],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(img, oct_pts, (32, 32, 215))  # Red in BGR
    cv2.polylines(img, [oct_pts], True, (245, 245, 245), max(1, w // 18), cv2.LINE_AA)

    if w >= 28:
        font_scale = max(0.30, w / 115.0)
        thickness = max(1, w // 28)
        text = "STOP"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        tx = cx - tw // 2
        ty = cy + th // 2
        cv2.putText(
            img,
            text,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (250, 250, 250),
            thickness,
            cv2.LINE_AA,
        )


def _render_scene_objects(
    img: np.ndarray,
    objects: List[Tuple[str, float, float]],
    cfg: CameraConfig,
) -> Tuple[np.ndarray, List[dict]]:
    """Render 3D objects sorted back-to-front and return image + ground-truth annotations."""
    # Sort farthest first for proper painter's algorithm occlusion
    sorted_objs = sorted(objects, key=lambda o: o[2], reverse=True)
    annotations: List[dict] = []

    for cls_name, x_w, z_w in sorted_objs:
        dims = cfg.object_dimensions[cls_name]
        x1, y1, x2, y2 = project_ground_object(cfg, x_w, z_w, dims.height, dims.width)
        # Clip to frame
        cx1 = max(0, min(cfg.image_width - 1, x1))
        cy1 = max(0, min(cfg.image_height - 1, y1))
        cx2 = max(0, min(cfg.image_width - 1, x2))
        cy2 = max(0, min(cfg.image_height - 1, y2))

        if (cx2 - cx1) < 8 or (cy2 - cy1) < 8:
            continue

        if cls_name == "cone":
            _draw_cone(img, (cx1, cy1, cx2, cy2))
        elif cls_name == "barrier":
            _draw_barrier(img, (cx1, cy1, cx2, cy2))
        elif cls_name == "stop_sign":
            _draw_stop_sign(img, (cx1, cy1, cx2, cy2))

        true_dist = math.hypot(x_w, z_w)
        annotations.append(
            {
                "class_name": cls_name,
                "class_id": CLASS_TO_ID[cls_name],
                "bbox_xyxy": [cx1, cy1, cx2, cy2],
                "world_x_m": round(x_w, 3),
                "world_z_m": round(z_w, 3),
                "true_distance_m": round(true_dist, 3),
            }
        )
    return img, annotations


def generate_navigation_dataset(
    output_dir: str | Path,
    cfg: Optional[CameraConfig] = None,
    num_train: int = 120,
    num_val: int = 30,
    num_test: int = 30,
    seed: int = 42,
) -> Path:
    """Create a complete YOLO-formatted navigation dataset with ground-truth depth manifest."""
    cfg = cfg or CameraConfig()
    out_root = Path(output_dir)
    rng = np.random.default_rng(seed)
    horizon_y = int(cfg.cy - cfg.fy * math.tan(math.radians(cfg.pitch_deg)))

    splits = {"train": num_train, "val": num_val, "test": num_test}
    gt_manifest: Dict[str, Dict[str, List[dict]]] = {}

    for split, count in splits.items():
        img_dir = out_root / "images" / split
        lbl_dir = out_root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        gt_manifest[split] = {}

        for idx in range(count):
            img = _draw_road_background(rng, cfg.image_width, cfg.image_height, horizon_y)
            num_objs = int(rng.integers(2, 6))
            placed: List[Tuple[str, float, float]] = []

            for k in range(num_objs):
                # Ensure balanced coverage across all 3 classes
                cls_name = CLASS_NAMES[(idx + k) % len(CLASS_NAMES)]
                z_w = float(rng.uniform(3.0, 20.0))
                max_x = max(1.0, z_w * 0.40)
                if cls_name == "stop_sign":
                    # Stop signs usually sit near the right/left roadside
                    x_w = float(rng.choice([-1, 1]) * rng.uniform(0.35 * max_x, 0.85 * max_x))
                else:
                    x_w = float(rng.uniform(-0.75 * max_x, 0.75 * max_x))
                placed.append((cls_name, x_w, z_w))

            img, anns = _render_scene_objects(img, placed, cfg)
            # Mild brightness/contrast jitter for domain robustness
            alpha = float(rng.uniform(0.90, 1.12))
            beta = float(rng.uniform(-10, 10))
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

            fname = f"scene_{split}_{idx:04d}.jpg"
            cv2.imwrite(str(img_dir / fname), img, [cv2.IMWRITE_JPEG_QUALITY, 94])

            yolo_lines = []
            for a in anns:
                x1, y1, x2, y2 = a["bbox_xyxy"]
                xc = ((x1 + x2) / 2.0) / cfg.image_width
                yc = ((y1 + y2) / 2.0) / cfg.image_height
                bw = (x2 - x1) / cfg.image_width
                bh = (y2 - y1) / cfg.image_height
                yolo_lines.append(f"{a['class_id']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            (lbl_dir / f"scene_{split}_{idx:04d}.txt").write_text(
                "\n".join(yolo_lines), encoding="utf-8"
            )
            gt_manifest[split][fname] = anns

    manifest_path = out_root / "ground_truth_depths.json"
    manifest_path.write_text(json.dumps(gt_manifest, indent=2), encoding="utf-8")

    yaml_path = out_root / "dataset.yaml"
    yaml_data = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
    }
    yaml_path.write_text(yaml.safe_dump(yaml_data, sort_keys=False), encoding="utf-8")
    return yaml_path


def generate_stereo_pair(
    cfg: Optional[CameraConfig] = None,
    seed: int = 7,
) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    """Generate a rectified stereo pair (left, right) with known baseline for epipolar geometry."""
    cfg = cfg or CameraConfig()
    rng = np.random.default_rng(seed)
    horizon_y = int(cfg.cy - cfg.fy * math.tan(math.radians(cfg.pitch_deg)))

    left_bg = _draw_road_background(rng, cfg.image_width, cfg.image_height, horizon_y)
    # Right camera is shifted +B along +X, so world objects have x_right = x_left - B
    objects = [
        ("cone", -1.1, 4.5),
        ("cone", 0.9, 6.2),
        ("barrier", 0.2, 10.5),
        ("stop_sign", 2.4, 8.0),
    ]
    left_img = left_bg.copy()
    right_img = left_bg.copy()
    left_img, anns_left = _render_scene_objects(left_img, objects, cfg)
    right_objs = [(c, x - cfg.stereo_baseline_m, z) for c, x, z in objects]
    right_img, _ = _render_scene_objects(right_img, right_objs, cfg)
    return left_img, right_img, anns_left


def generate_moving_cone_sequence(
    cfg: Optional[CameraConfig] = None,
    num_frames: int = 12,
    seed: int = 11,
) -> List[Tuple[np.ndarray, List[dict]]]:
    """Generate a sequence of frames where cones move across the robot's field of view."""
    cfg = cfg or CameraConfig()
    rng = np.random.default_rng(seed)
    horizon_y = int(cfg.cy - cfg.fy * math.tan(math.radians(cfg.pitch_deg)))
    base_bg = _draw_road_background(rng, cfg.image_width, cfg.image_height, horizon_y)

    frames: List[Tuple[np.ndarray, List[dict]]] = []
    for t in range(num_frames):
        frame = base_bg.copy()
        # Moving cone approaching and drifting right; static barrier + stop sign for reference
        objs = [
            ("cone", -1.6 + 0.22 * t, 9.0 - 0.35 * t),
            ("cone", 1.2 - 0.08 * t, 7.2 - 0.20 * t),
            ("barrier", -0.3, 13.0),
            ("stop_sign", 2.5, 10.0),
        ]
        frame, anns = _render_scene_objects(frame, objs, cfg)
        frames.append((frame, anns))
    return frames
