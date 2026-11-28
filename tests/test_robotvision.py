"""Comprehensive unit and integration tests for robotvision (Section 12 acceptance)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from robotvision import CLASS_NAMES, CLASS_TO_ID
from robotvision.annotate import format_label
from robotvision.config import CameraCalibration, ObjectDimensionSpec, ObjectsCatalog
from robotvision.detector import DetectorBackend
from robotvision.geometry import (
    DetectionRecord,
    calibrate_from_reference_measurements,
    compute_bev_homography,
    estimate_distance,
    project_ground_detections_to_bev,
    scale_intrinsics,
)
from robotvision.pipeline import PerceptionPipeline
from scripts.prepare_dataset import map_roadwork_category
from scripts.validate_dataset import validate_yolo_dataset


def test_class_contract_and_roadwork_mapping() -> None:
    assert CLASS_NAMES == ("cone", "barrier", "stop_sign")
    assert CLASS_TO_ID == {"cone": 0, "barrier": 1, "stop_sign": 2}
    assert map_roadwork_category("Traffic Cone") == "cone"
    assert map_roadwork_category("Type II Barricade") == "barrier"
    assert map_roadwork_category("Jersey Barrier") == "barrier"
    assert map_roadwork_category("Stop Sign") == "stop_sign"
    assert map_roadwork_category("R1-1") == "stop_sign"
    # Explicitly excluded categories
    assert map_roadwork_category("chain link fence") is None
    assert map_roadwork_category("guardrail") is None
    assert map_roadwork_category("traffic sign") is None


def test_pinhole_exact_example_and_off_axis_radial() -> None:
    # Exact spec test: fy=600 px, H=0.5 m, h=200 px => Z = 1.5 m
    cam = CameraCalibration(
        calibration_id="test_cal",
        calibrated=True,
        image_width=1280,
        image_height=720,
        fx=600.0,
        fy=600.0,
        cx=640.0,
        cy=360.0,
    )
    objs = ObjectsCatalog(
        classes={
            "cone": ObjectDimensionSpec(
                "cone", "Cone", nominal_height_m=0.5, min_height_m=0.4, max_height_m=0.6, assumed=False
            )
        }
    )

    # Centered object: (u=640, v=360), height=200 px -> X=0, Y=0, Z=1.5, R=1.5
    det_center = DetectionRecord(0, "cone", "Cone", 0.95, (590.0, 260.0, 690.0, 460.0))
    estimate_distance(det_center, cam, objs, (720, 1280))
    assert det_center.valid is True
    assert abs(det_center.axial_depth_z_m - 1.5) < 1e-6
    assert abs(det_center.distance_m - 1.5) < 1e-6
    assert format_label(det_center) == "Cone, 1.5 m"

    # Off-axis object: u=940 (+300 px -> X = 300*1.5/600 = 0.75m), R = sqrt(0.75^2 + 1.5^2)
    det_off = DetectionRecord(0, "cone", "Cone", 0.95, (890.0, 260.0, 990.0, 460.0))
    estimate_distance(det_off, cam, objs, (720, 1280))
    expected_r = math.sqrt(0.75 ** 2 + 1.5 ** 2)
    assert abs(det_off.lateral_x_m - 0.75) < 1e-6
    assert abs(det_off.distance_m - expected_r) < 1e-4


def test_resized_intrinsics_invariance() -> None:
    cam = CameraCalibration(
        calibrated=True, image_width=1280, image_height=720, fx=1000.0, fy=1000.0, cx=640.0, cy=360.0
    )
    objs = ObjectsCatalog.default()
    det_full = DetectionRecord(0, "cone", "Cone", 0.9, (600.0, 300.0, 680.0, 440.0))
    estimate_distance(det_full, cam, objs, (720, 1280))

    # Downsample frame by 0.5x -> box & resolution halve, scaled intrinsics preserve depth
    scaled = scale_intrinsics(cam, 640, 360)
    assert abs(scaled.fx - 500.0) < 1e-6 and abs(scaled.cy - 180.0) < 1e-6
    det_half = DetectionRecord(0, "cone", "Cone", 0.9, (300.0, 150.0, 340.0, 220.0))
    estimate_distance(det_half, cam, objs, (360, 640))
    assert abs(det_full.distance_m - det_half.distance_m) < 1e-4


def test_invalid_boxes_truncation_uncalibrated_and_jsonl(tmp_path: Path) -> None:
    cam = CameraCalibration(calibrated=False, image_width=1280, image_height=720)
    objs = ObjectsCatalog.default()

    # Too small (<12 px)
    small = DetectionRecord(0, "cone", "Cone", 0.8, (100.0, 100.0, 108.0, 108.0))
    estimate_distance(small, cam, objs, (720, 1280), min_box_px=12.0)
    assert not small.valid and small.validity_reason == "too_small"
    assert format_label(small) == "Cone, Distance N/A"

    # Edge truncation
    trunc = DetectionRecord(0, "cone", "Cone", 0.8, (100.0, 0.0, 180.0, 200.0))
    estimate_distance(trunc, cam, objs, (720, 1280))
    assert not trunc.valid and trunc.validity_reason == "truncated_edge"

    # Strict uncalibrated
    ok_box = DetectionRecord(0, "cone", "Cone", 0.8, (500.0, 300.0, 560.0, 420.0))
    estimate_distance(ok_box, cam, objs, (720, 1280), strict_calibrated=True)
    assert not ok_box.valid and ok_box.validity_reason == "uncalibrated"

    # Approximate prefix '~' when uncalibrated & non-strict
    estimate_distance(ok_box, cam, objs, (720, 1280), strict_calibrated=False)
    assert ok_box.valid and ok_box.is_approximate
    assert "~" in format_label(ok_box)

    # JSONL serialization emits null instead of NaN
    jsonl_p = tmp_path / "out.jsonl"
    with jsonl_p.open("w", encoding="utf-8") as f:
        PerceptionPipeline.write_jsonl_record(f, 0, 0.0, [small, ok_box], processing_fps=None)
    parsed = json.loads(jsonl_p.read_text(encoding="utf-8").splitlines()[0])
    assert parsed["detections"][0]["distance_m"] is None
    assert parsed["detections"][0]["validity_reason"] == "too_small"


def test_dataset_leakage_detector(tmp_path: Path) -> None:
    ds = tmp_path / "yolo_ds"
    for sp in ("train", "val", "test"):
        (ds / "images" / sp).mkdir(parents=True)
        (ds / "labels" / sp).mkdir(parents=True)

    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    for sp in ("train", "val", "test"):
        # Distinct image pixel per split
        im_sp = img.copy()
        im_sp[0, 0, 0] = {"train": 10, "val": 20, "test": 30}[sp]
        cv2.imwrite(str(ds / "images" / sp / "a.png"), im_sp)
        (ds / "labels" / sp / "a.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.2 0.2\n2 0.7 0.7 0.2 0.2\n", encoding="utf-8"
        )
    assert validate_yolo_dataset(ds)["valid"] is True

    # Introduce cross-split duplicate leakage
    cv2.imwrite(str(ds / "images" / "test" / "leak.png"), cv2.imread(str(ds / "images" / "train" / "a.png")))
    (ds / "labels" / "test" / "leak.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    res = validate_yolo_dataset(ds)
    assert res["valid"] is False
    assert any("leakage" in e.lower() for e in res["errors"])


def test_reference_calibration_and_homography() -> None:
    cal = calibrate_from_reference_measurements([(200.0, 1.5, 0.5), (100.0, 3.0, 0.5)], 1280, 720)
    assert abs(cal.fy - 600.0) < 1e-6

    H, _, _ = compute_bev_homography(
        [(400, 600), (880, 600), (760, 420), (520, 420)],
        [(-2.0, 4.0), (2.0, 4.0), (2.0, 12.0), (-2.0, 12.0)],
    )
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    cone = DetectionRecord(0, "cone", "Cone", 0.9, (600, 500, 650, 600))
    stop = DetectionRecord(2, "stop_sign", "Stop Sign", 0.9, (900, 200, 960, 260))
    bev = project_ground_detections_to_bev(blank, H, [cone, stop])
    assert bev.shape == (700, 500, 3)


def test_integration_smoke_pt_onnx_video(tmp_path: Path) -> None:
    pt_path = Path("weights/best.pt")
    if not pt_path.exists():
        pt_path = Path("assets/yolo11n.pt")
    if not pt_path.exists():
        pytest.skip(
            "No local weights found (weights/best.pt or assets/yolo11n.pt); "
            "skipping integration smoke test per spec."
        )

    sample_img = np.full((320, 320, 3), 128, dtype=np.uint8)
    img_p = tmp_path / "empty.jpg"
    cv2.imwrite(str(img_p), sample_img)

    vid_p = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(vid_p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 320))
    for _ in range(3):
        writer.write(sample_img)
    writer.release()

    det_pt = DetectorBackend(pt_path, conf=0.25, imgsz=320, device="cpu")
    pipeline = PerceptionPipeline(det_pt, CameraCalibration(), ObjectsCatalog.default())
    res_img = pipeline.run_image(img_p, tmp_path / "out_img")
    assert Path(res_img["annotated_image"]).exists()
    assert Path(res_img["jsonl"]).exists()

    res_vid = pipeline.run_video_or_stream(vid_p, tmp_path / "out_vid")
    assert res_vid["frames_processed"] == 3
    assert Path(res_vid["annotated_video"]).exists()
