"""Unit and integration tests for all robotics assessment modules."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.config import CameraConfig
from src.datasets.bdd100k import BDD100KConverter
from src.datasets.synthetic_scenes import (
    generate_moving_cone_sequence,
    generate_navigation_dataset,
    generate_stereo_pair,
    project_ground_object,
)
from src.detection.predictor import Detection
from src.distance.estimator import DistanceEstimator, evaluate_distance_accuracy
from src.distance.visualizer import annotate_detections, format_detection_label
from src.geometry.bev_homography import BirdEyeViewMapper
from src.geometry.epipolar import StereoEpipolarEstimator, derive_disparity_depth
from src.geometry.optical_flow import ConeOpticalFlowTracker
from src.optimization.prune_quantize import measure_sparsity


def test_bdd100k_json_and_seg_conversion(tmp_path: Path) -> None:
    img_dir = tmp_path / "bdd_imgs"
    mask_dir = tmp_path / "bdd_masks"
    out_dir = tmp_path / "yolo_out"
    img_dir.mkdir()
    mask_dir.mkdir()

    # Dummy 1280x720 image + segmentation mask containing a cone (trainId=33)
    dummy_img = np.zeros((720, 1280, 3), dtype=np.uint8)
    cv2.imwrite(str(img_dir / "sample01.jpg"), dummy_img)
    mask = np.zeros((720, 1280), dtype=np.uint8)
    mask[400:480, 600:640] = 33  # traffic cone
    cv2.imwrite(str(mask_dir / "sample01.png"), mask)

    det_json = [
        {
            "name": "sample01.jpg",
            "labels": [
                {
                    "category": "traffic sign",
                    "attributes": {"type": "stop"},
                    "box2d": {"x1": 900.0, "y1": 220.0, "x2": 970.0, "y2": 295.0},
                },
                {
                    "category": "car",
                    "box2d": {"x1": 100.0, "y1": 300.0, "x2": 300.0, "y2": 450.0},
                },
            ],
        }
    ]
    json_path = tmp_path / "bdd_det.json"
    json_path.write_text(json.dumps(det_json), encoding="utf-8")

    converter = BDD100KConverter()
    stats = converter.convert_split(
        images_dir=img_dir,
        output_dir=out_dir,
        split_name="train",
        det_json_path=json_path,
        seg_masks_dir=mask_dir,
    )

    assert stats.images_processed == 1
    assert stats.images_with_targets == 1
    assert stats.class_counts["stop_sign"] == 1
    assert stats.class_counts["cone"] == 1
    lbl_lines = (out_dir / "labels" / "train" / "sample01.txt").read_text(encoding="utf-8").splitlines()
    assert len(lbl_lines) == 2


def test_geometric_distance_estimator_accuracy() -> None:
    cfg = CameraConfig()
    estimator = DistanceEstimator(cfg, method="hybrid")

    # Project a cone at (X=0.8m, Z=6.0m) -> exact true radial distance
    dims = cfg.object_dimensions["cone"]
    x1, y1, x2, y2 = project_ground_object(cfg, 0.8, 6.0, dims.height, dims.width)
    est = estimator.estimate_object("cone", 0.95, (x1, y1, x2, y2))

    true_d = math.hypot(0.8, 6.0)
    assert abs(est.distance_m - true_d) < 0.35

    label = format_detection_label("stop_sign", 3.2, cfg.display_names)
    assert label == "Stop Sign, 3.2m"
    assert format_detection_label("cone", 1.5, cfg.display_names) == "Cone, 1.5m"


def test_annotate_and_evaluate_distance(tmp_path: Path) -> None:
    yaml_path = generate_navigation_dataset(tmp_path / "ds", num_train=4, num_val=2, num_test=2)
    assert yaml_path.exists()
    manifest = json.loads((tmp_path / "ds" / "ground_truth_depths.json").read_text(encoding="utf-8"))
    first_name, gt_objs = next(iter(manifest["test"].items()))

    cfg = CameraConfig()
    estimator = DistanceEstimator(cfg, method="hybrid")
    ests = estimator.estimate_batch(
        [{"class_name": o["class_name"], "confidence": 0.9, "bbox_xyxy": o["bbox_xyxy"]} for o in gt_objs]
    )
    metrics = evaluate_distance_accuracy(ests, gt_objs)
    assert metrics["matched"] == len(gt_objs)
    assert metrics["mae_m"] < 0.5

    img = cv2.imread(str(tmp_path / "ds" / "images" / "test" / first_name))
    annotated = annotate_detections(img, ests, cfg.display_names)
    assert annotated.shape == img.shape


def test_measure_sparsity_after_pruning() -> None:
    conv = nn.Conv2d(3, 8, kernel_size=3, bias=False)
    with torch.no_grad():
        conv.weight[:4] = 0.0
    model = nn.Sequential(conv)
    assert abs(measure_sparsity(model) - 0.5) < 1e-6


def test_extra_credit_epipolar_bev_and_flow() -> None:
    cfg = CameraConfig()

    # 1. Epipolar disparity-depth formula & SGBM
    assert abs(derive_disparity_depth(1050.0, 0.12, 21.0) - 6.0) < 1e-5
    left, right, _ = generate_stereo_pair(cfg)
    epi = StereoEpipolarEstimator(cfg.fx, cfg.stereo_baseline_m)
    res = epi.run(left, right)
    assert res.epipolar_vis.shape[1] == left.shape[1] * 2
    assert res.depth_vis.shape[:2] == left.shape[:2]

    # 2. Bird's-Eye View Homography
    bev_mapper = BirdEyeViewMapper(cfg, bev_size=(400, 600))
    est = DistanceEstimator(cfg).estimate_object("cone", 0.9, project_ground_object(cfg, 0.0, 5.0, 0.70, 0.38))
    bev = bev_mapper.warp_to_bev(left, [est])
    assert bev.shape == (600, 400, 3)

    # 3. Optical Flow on moving cones
    seq = generate_moving_cone_sequence(cfg, num_frames=4)
    tracker = ConeOpticalFlowTracker()
    for frame, anns in seq:
        cones = [
            Detection(0, "cone", 1.0, tuple(a["bbox_xyxy"]))
            for a in anns
            if a["class_name"] == "cone"
        ]
        vis, motions = tracker.update(frame, cones)
        assert vis.shape == frame.shape
    assert len(motions) == 2
    assert any(m.speed_px_per_frame > 0.2 for m in motions)
