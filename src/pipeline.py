"""End-to-end sequential runner for the Robotics Navigation Assessment.

Executes all required and optional (extra-credit) stages in order:
1. Dataset preparation (synthetic perspective scenes + optional BDD100K merge)
2. Transfer learning fine-tuning (YOLO11n + optional YOLOv8s backbone comparison)
3. Geometric distance estimation + annotated bounding-box visualizations
4. Edge optimization (L1 pruning, ONNX FP32, ONNX INT8 quantization) & CPU/GPU FPS benchmark
5. Extra Credit: Epipolar Geometry, Bird's-Eye View Homography, and Cone Optical Flow
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.config import CameraConfig
from src.datasets.synthetic_scenes import (
    generate_moving_cone_sequence,
    generate_navigation_dataset,
    generate_stereo_pair,
)
from src.detection.predictor import Detection, UnifiedDetector
from src.detection.trainer import train_detector
from src.distance.estimator import DistanceEstimator, evaluate_distance_accuracy
from src.distance.visualizer import annotate_detections
from src.geometry.bev_homography import BirdEyeViewMapper
from src.geometry.epipolar import StereoEpipolarEstimator
from src.geometry.optical_flow import ConeOpticalFlowTracker
from src.optimization.benchmark import benchmark_detector_variants
from src.optimization.prune_quantize import export_onnx_and_quantize


def _plot_benchmark_chart(report_dict: dict, out_path: Path) -> None:
    """Save before-vs-after FPS and model size comparison chart."""
    variants = report_dict.get("variants", [])
    if not variants:
        return
    labels = [f"{v['variant_name']}\n({v['device']})" for v in variants]
    fps_vals = [v["fps"] for v in variants]
    sizes = [v["size_mb"] for v in variants]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    bars1 = ax1.bar(labels, fps_vals, color=["#2b6cb0", "#38a169", "#dd6b20", "#805ad5", "#319795", "#2c7a7b"][: len(labels)])
    ax1.set_title("Inference Throughput (FPS)")
    ax1.set_ylabel("Frames Per Second (higher is better)")
    ax1.tick_params(axis="x", rotation=28, labelsize=8.5)
    for b, val in zip(bars1, fps_vals):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{val:.1f}", ha="center", va="bottom", fontsize=9)

    bars2 = ax2.bar(labels, sizes, color=["#4a5568", "#718096", "#3182ce", "#2f855a", "#b7791f", "#553c9a"][: len(labels)])
    ax2.set_title("Model Footprint (MB)")
    ax2.set_ylabel("File Size (MB, lower is better)")
    ax2.tick_params(axis="x", rotation=28, labelsize=8.5)
    for b, val in zip(bars2, sizes):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{val:.2f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


def run_full_pipeline(
    data_dir: str | Path = "data/navigation_dataset",
    outputs_dir: str | Path = "outputs",
    camera_yaml: str | Path = "configs/camera_intrinsics.yaml",
    epochs: int = 8,
    imgsz: int = 416,
    num_train: int = 90,
    num_val: int = 24,
    num_test: int = 24,
    backbone: str = "yolo11n.pt",
    compare_backbone: str | None = "yolov8n.pt",
) -> dict:
    """Execute the full sequential assessment pipeline and return structured summary."""
    out_root = Path(outputs_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cfg = CameraConfig.from_yaml(camera_yaml)

    # 1. Dataset Generation
    print("\n[Step 1/5] Generating perspective-projected navigation dataset...")
    dataset_yaml = generate_navigation_dataset(
        output_dir=data_dir,
        cfg=cfg,
        num_train=num_train,
        num_val=num_val,
        num_test=num_test,
    )
    gt_manifest = json.loads((Path(data_dir) / "ground_truth_depths.json").read_text(encoding="utf-8"))
    test_images = sorted((Path(data_dir) / "images" / "test").glob("*.jpg"))

    # 2. Transfer Learning Fine-Tuning
    print(f"\n[Step 2/5] Fine-tuning pretrained {backbone} via transfer learning...")
    train_res = train_detector(
        data_yaml=dataset_yaml,
        model_weights=backbone,
        epochs=epochs,
        imgsz=imgsz,
        batch=8,
        project=out_root / "runs",
        name="baseline_detector",
        freeze=10,
        workers=0,
    )

    variant_paths: Dict[str, Path] = {"Baseline (.pt)": train_res.best_weights_path}

    # Optional lightweight backbone comparison (e.g. yolov8n vs yolo11n)
    if compare_backbone:
        print(f"[Step 2b] Fine-tuning comparison backbone {compare_backbone}...")
        cmp_res = train_detector(
            data_yaml=dataset_yaml,
            model_weights=compare_backbone,
            epochs=max(4, epochs // 2),
            imgsz=imgsz,
            batch=8,
            project=out_root / "runs",
            name="compare_backbone",
            freeze=10,
            workers=0,
        )
        variant_paths[f"Backbone ({Path(compare_backbone).stem})"] = cmp_res.best_weights_path

    # 3. Distance Estimation & Annotated Visualizations
    print("\n[Step 3/5] Running detection + geometric distance estimation...")
    detector = UnifiedDetector(train_res.best_weights_path, conf_threshold=0.25, imgsz=imgsz)
    estimator = DistanceEstimator(cfg, method="hybrid")

    det_vis_dir = out_root / "detections_annotated"
    det_vis_dir.mkdir(parents=True, exist_ok=True)
    all_dist_metrics: List[dict] = []

    for idx, img_path in enumerate(test_images):
        frame = cv2.imread(str(img_path))
        dets = detector.predict(frame)
        estimates = estimator.estimate_batch([d.to_dict() for d in dets])
        gt_objs = gt_manifest.get("test", {}).get(img_path.name, [])
        if gt_objs and estimates:
            all_dist_metrics.append(evaluate_distance_accuracy(estimates, gt_objs))
        if idx < 6:
            annotated = annotate_detections(frame, estimates, cfg.display_names)
            cv2.imwrite(str(det_vis_dir / f"annotated_{img_path.name}"), annotated)

    valid_dist = [m for m in all_dist_metrics if m["matched"] > 0]
    distance_summary = {
        "frames_evaluated": len(valid_dist),
        "total_matched_objects": int(sum(m["matched"] for m in valid_dist)),
        "mean_mae_m": round(float(np.mean([m["mae_m"] for m in valid_dist])), 3) if valid_dist else None,
        "mean_rel_err_pct": round(float(np.mean([m["mean_rel_err_pct"] for m in valid_dist])), 2) if valid_dist else None,
    }

    # 4. Edge Optimization (Pruning + ONNX + INT8 Quantization) & FPS Benchmarking
    print("\n[Step 4/5] Applying L1 pruning, ONNX export & INT8 quantization...")
    opt_dir = out_root / "optimized_models"
    opt_artifacts = export_onnx_and_quantize(
        weights_path=train_res.best_weights_path,
        export_dir=opt_dir,
        imgsz=imgsz,
        prune_amount=0.15,
        calib_images=test_images[:12],
    )
    variant_paths["Pruned 15% (.pt)"] = opt_artifacts.pruned_pt
    variant_paths["ONNX FP32"] = opt_artifacts.onnx_fp32
    variant_paths["ONNX INT8 Dynamic"] = opt_artifacts.onnx_int8_dynamic
    if opt_artifacts.onnx_int8_static:
        variant_paths["ONNX INT8 Static"] = opt_artifacts.onnx_int8_static

    bench_report = benchmark_detector_variants(
        variant_paths=variant_paths,
        image_paths=test_images,
        imgsz=imgsz,
        max_images=12,
        repeats=2,
    )
    bench_json_path = out_root / "benchmark_report.json"
    bench_report.save_json(bench_json_path)
    _plot_benchmark_chart(json.loads(bench_json_path.read_text(encoding="utf-8")), out_root / "benchmark_comparison.png")

    # 5. Extra Credit: Epipolar Geometry, BEV Homography, Optical Flow
    print("\n[Step 5/5] Running extra-credit modules (Epipolar, BEV Homography, Optical Flow)...")
    extra_dir = out_root / "extra_credit"
    extra_dir.mkdir(parents=True, exist_ok=True)

    # 5a. Epipolar Geometry & Stereo Depth
    left_img, right_img, left_anns = generate_stereo_pair(cfg)
    epi = StereoEpipolarEstimator(focal_px=cfg.fx, baseline_m=cfg.stereo_baseline_m)
    epi_res = epi.run(left_img, right_img)
    cv2.imwrite(str(extra_dir / "epipolar_lines.jpg"), epi_res.epipolar_vis)
    cv2.imwrite(str(extra_dir / "stereo_disparity_depth.jpg"), epi_res.depth_vis)

    # 5b. Homography / Bird's-Eye View
    bev_mapper = BirdEyeViewMapper(cfg)
    sample_frame = cv2.imread(str(test_images[0]))
    sample_dets = detector.predict(sample_frame)
    sample_ests = estimator.estimate_batch([d.to_dict() for d in sample_dets])
    bev_img = bev_mapper.warp_to_bev(sample_frame, sample_ests)
    cv2.imwrite(str(extra_dir / "bev_homography.jpg"), bev_img)

    # 5c. Optical Flow on Moving Cones
    flow_tracker = ConeOpticalFlowTracker()
    seq = generate_moving_cone_sequence(cfg, num_frames=8)
    flow_summary: List[dict] = []
    for f_idx, (seq_frame, seq_anns) in enumerate(seq):
        # Use detector if cones are detected, fallback to ground-truth cone boxes to guarantee visualization
        det_cones = [d for d in detector.predict(seq_frame) if d.class_name == "cone"]
        if not det_cones:
            det_cones = [
                Detection(
                    class_id=0,
                    class_name="cone",
                    confidence=1.0,
                    bbox_xyxy=tuple(a["bbox_xyxy"]),
                )
                for a in seq_anns
                if a["class_name"] == "cone"
            ]
        flow_vis, motions = flow_tracker.update(seq_frame, det_cones)
        if f_idx in (1, 4, 7):
            cv2.imwrite(str(extra_dir / f"optical_flow_frame_{f_idx:02d}.jpg"), flow_vis)
        if motions:
            flow_summary.append(
                {
                    "frame": f_idx,
                    "tracked_cones": len(motions),
                    "mean_speed_px_per_frame": round(float(np.mean([m.speed_px_per_frame for m in motions])), 2),
                }
            )

    summary = {
        "training": {
            "backbone": train_res.model_name,
            "device": train_res.device,
            "metrics": {k: round(v, 4) for k, v in train_res.metrics.items()},
            "best_weights": str(train_res.best_weights_path),
        },
        "distance_estimation": distance_summary,
        "optimization": {
            "sparsity_before": round(opt_artifacts.sparsity_before, 4),
            "sparsity_after_pruning": round(opt_artifacts.sparsity_after_pruning, 4),
            "sizes_mb": opt_artifacts.sizes_mb,
            "benchmark_markdown": bench_report.to_markdown_table(),
        },
        "extra_credit": {
            "epipolar_inliers": epi_res.num_inliers,
            "bev_output": str(extra_dir / "bev_homography.jpg"),
            "optical_flow_frames": flow_summary,
        },
    }
    (out_root / "assessment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Robotics Navigation Perception Assessment Pipeline")
    parser.add_argument("--epochs", type=int, default=8, help="Transfer learning epochs")
    parser.add_argument("--imgsz", type=int, default=416, help="Inference/training image size")
    parser.add_argument("--backbone", type=str, default="yolo11n.pt", help="Primary pretrained weights")
    parser.add_argument("--compare-backbone", type=str, default="yolov8n.pt", help="Secondary backbone for comparison")
    args = parser.parse_args()

    summary = run_full_pipeline(
        epochs=args.epochs,
        imgsz=args.imgsz,
        backbone=args.backbone,
        compare_backbone=args.compare_backbone if args.compare_backbone else None,
    )
    print("\n=== BENCHMARK RESULTS ===")
    print(summary["optimization"]["benchmark_markdown"])
    print("\n=== DISTANCE ESTIMATION ===")
    print(json.dumps(summary["distance_estimation"], indent=2))


if __name__ == "__main__":
    main()
