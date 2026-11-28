"""Build the sequential Google Colab notebook (`notebooks/robotics_assessment_colab.ipynb`)."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def build_notebook(out_path: str | Path = "notebooks/robotics_assessment_colab.ipynb") -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# Object Detection + Geometric Distance Estimation + Edge Optimization for Robotics Navigation

This notebook implements the entire assessment **sequentially**, designed to run on **Google Colab GPU (T4 / L4 / A100)** as well as local CPU:

1. **Environment & Hardware Setup** (GPU check)
2. **Dataset Pipeline (BDD100K + Supplementary / Perspective Navigation Dataset)**
   - Explains BDD100K's 10-class 2D taxonomy (`traffic sign` vs missing `cone`/`barrier`) and converts both BDD100K 2D JSON / 40-class segmentation masks and supplementary data into unified YOLO format (`0: cone`, `1: barrier`, `2: stop_sign`).
3. **Object Detection (Transfer Learning)**
   - Fine-tunes `YOLO11n` (and compares against `YOLOv8n`/`YOLOv8s` backbones).
4. **Geometric Distance Estimation**
   - Combines pinhole height geometry $Z = \\frac{f_y H_{\\text{real}}}{h_{\\text{px}}}$ and ground-plane ray intersection $Z = \\frac{H_{\\text{cam}}}{\\tan(\\theta + \\arctan((v_{\\text{bot}} - c_y)/f_y))}$.
   - Annotates detections as `Cone, 1.5m`, `Barrier, 4.1m`, `Stop Sign, 3.2m`.
5. **Optimization for Edge Devices + CPU vs GPU FPS Comparison**
   - Applies L1 unstructured pruning, ONNX FP32 export, and ONNX Runtime INT8 quantization.
   - Compares **before vs. after** model size, mAP/accuracy, and FPS on both **CPU** and **GPU**.
6. **Optional Extra Credit**
   - **Epipolar Geometry**: Disparity–depth derivation ($Z = f B / d$), Fundamental matrix, epipolar lines, and StereoSGBM depth.
   - **Homography / Perspective Transform**: Bird's-Eye View (BEV) metric occupancy warp.
   - **Optical Flow**: Sparse Lucas-Kanade + Dense Farnebäck tracking for moving cones."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Step 0: Install dependencies & clone/verify repository on Google Colab
import os, subprocess, torch

if not os.path.exists("src"):
    print("Tip: Upload this repository or clone your git repo here, e.g.:")
    print("!git clone <YOUR_GIT_REPO_URL> && %cd <REPO_DIR>")

!pip -q install ultralytics onnx onnxruntime onnxscript opencv-python-headless pyyaml matplotlib scipy

print("PyTorch:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Device:", torch.cuda.get_device_name(0))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## Section 1: Dataset Preparation (BDD100K & Navigation Obstacles)

> **Important Note on BDD100K:**
> The official BDD100K 10-class 2D bounding-box detection split contains `pedestrian`, `rider`, `car`, `truck`, `bus`, `train`, `motorcycle`, `bicycle`, `traffic light`, and `traffic sign`.
> - `traffic sign` groups all road signs together (including stop signs).
> - `traffic cone` and `barrier` are **not** separate classes in the 10-class 2D bounding-box JSON (they appear in the 40-class segmentation masks or supplementary datasets like Roboflow/Open Images).
>
> Below, we support converting BDD100K JSON + segmentation masks via `BDD100KConverter` **and** generate a calibrated perspective-projected navigation dataset with exact 3D ground-truth depths."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from pathlib import Path
from src.config import CameraConfig
from src.datasets.bdd100k import BDD100KConverter
from src.datasets.synthetic_scenes import generate_navigation_dataset

cfg = CameraConfig.from_yaml("configs/camera_intrinsics.yaml")

# Optional: If you mounted Google Drive with BDD100K, convert it into YOLO format:
BDD_IMAGES = Path("/content/bdd100k/images/100k/train")
BDD_JSON = Path("/content/bdd100k/labels/bdd100k_labels_images_train.json")
if BDD_IMAGES.exists() and BDD_JSON.exists():
    converter = BDD100KConverter(include_generic_traffic_sign_as_stop_sign=False)
    stats = converter.convert_split(BDD_IMAGES, "data/bdd100k_yolo", split_name="train", det_json_path=BDD_JSON, max_images=1000)
    print("BDD100K conversion stats:", stats)

# Generate calibrated 3-class robotics dataset (cones, barriers, stop signs)
dataset_yaml = generate_navigation_dataset(
    output_dir="data/navigation_dataset",
    cfg=cfg,
    num_train=300,
    num_val=60,
    num_test=60,
)
print("Dataset YAML ready:", dataset_yaml)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## Section 2: Object Detection via Transfer Learning

We fine-tune pretrained `YOLO11n` (and compare against `YOLOv8s` / `YOLOv8n`) with frozen initial backbone layers on our 3 navigation classes (`cone`, `barrier`, `stop_sign`)."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from src.detection.trainer import train_detector

EPOCHS = 25 if torch.cuda.is_available() else 8
IMGSZ = 640 if torch.cuda.is_available() else 416

yolo11_res = train_detector(
    data_yaml=dataset_yaml,
    model_weights="yolo11n.pt",
    epochs=EPOCHS,
    imgsz=IMGSZ,
    batch=16 if torch.cuda.is_available() else 8,
    project="outputs/runs",
    name="colab_yolo11n",
    freeze=10,
)
print("YOLO11n Metrics:", yolo11_res.metrics)

yolov8s_res = train_detector(
    data_yaml=dataset_yaml,
    model_weights="yolov8s.pt",
    epochs=EPOCHS,
    imgsz=IMGSZ,
    batch=16 if torch.cuda.is_available() else 8,
    project="outputs/runs",
    name="colab_yolov8s",
    freeze=10,
)
print("YOLOv8s Metrics:", yolov8s_res.metrics)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## Section 3: Geometric Distance Estimation

Using calibrated camera intrinsics $(f_x, f_y, c_x, c_y)$, mounting height $H_{\\text{cam}}$, and pitch $\\theta$, we estimate radial distance $D = \\sqrt{X^2 + Z^2}$ and format bounding-box labels as `Cone, 1.5m`, `Stop Sign, 3.2m`, `Barrier, 4.0m`."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import cv2, json
import matplotlib.pyplot as plt
from src.detection.predictor import UnifiedDetector
from src.distance.estimator import DistanceEstimator, evaluate_distance_accuracy
from src.distance.visualizer import annotate_detections

detector = UnifiedDetector(yolo11_res.best_weights_path, conf_threshold=0.25, imgsz=IMGSZ)
estimator = DistanceEstimator(cfg, method="hybrid")

test_imgs = sorted(Path("data/navigation_dataset/images/test").glob("*.jpg"))
gt_manifest = json.loads(Path("data/navigation_dataset/ground_truth_depths.json").read_text())

sample = cv2.imread(str(test_imgs[0]))
dets = detector.predict(sample)
ests = estimator.estimate_batch([d.to_dict() for d in dets])
annotated = annotate_detections(sample, ests, cfg.display_names)

plt.figure(figsize=(11, 6))
plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.title("Annotated Detection + Geometric Distance Estimation")
plt.show()

acc = evaluate_distance_accuracy(ests, gt_manifest["test"][test_imgs[0].name])
print("Sample distance accuracy:", acc)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## Section 4: Edge Optimization (Pruning, Quantization, Backbone Swap) & CPU vs GPU FPS"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from src.optimization.prune_quantize import export_onnx_and_quantize
from src.optimization.benchmark import benchmark_detector_variants

opt_artifacts = export_onnx_and_quantize(
    weights_path=yolo11_res.best_weights_path,
    export_dir="outputs/optimized_models",
    imgsz=IMGSZ,
    prune_amount=0.30,
    calib_images=test_imgs[:15],
)
print(f"Sparsity before: {opt_artifacts.sparsity_before:.2%} -> after L1 pruning: {opt_artifacts.sparsity_after_pruning:.2%}")
print("Model sizes (MB):", opt_artifacts.sizes_mb)

variants = {
    "YOLOv8s (Heavy Backbone)": yolov8s_res.best_weights_path,
    "YOLO11n Baseline (.pt)": opt_artifacts.baseline_pt,
    "YOLO11n Pruned 30% (.pt)": opt_artifacts.pruned_pt,
    "YOLO11n ONNX FP32": opt_artifacts.onnx_fp32,
    "YOLO11n ONNX INT8 Dynamic": opt_artifacts.onnx_int8_dynamic,
}
if opt_artifacts.onnx_int8_static:
    variants["YOLO11n ONNX INT8 Static"] = opt_artifacts.onnx_int8_static

report = benchmark_detector_variants(variants, test_imgs, imgsz=IMGSZ, max_images=15, repeats=3)
print(report.to_markdown_table())"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## Section 5: Optional Extra Credit (Epipolar Geometry, Homography BEV, Optical Flow)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from src.datasets.synthetic_scenes import generate_stereo_pair, generate_moving_cone_sequence
from src.geometry.epipolar import StereoEpipolarEstimator, derive_disparity_depth
from src.geometry.bev_homography import BirdEyeViewMapper
from src.geometry.optical_flow import ConeOpticalFlowTracker
from src.detection.predictor import Detection

# 5a. Epipolar Geometry: Z = (f * B) / d
left_img, right_img, _ = generate_stereo_pair(cfg)
epi = StereoEpipolarEstimator(focal_px=cfg.fx, baseline_m=cfg.stereo_baseline_m)
epi_res = epi.run(left_img, right_img)
print("Epipolar RANSAC inliers:", epi_res.num_inliers)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].imshow(cv2.cvtColor(epi_res.epipolar_vis, cv2.COLOR_BGR2RGB)); axes[0].set_title("Epipolar Lines (F)"); axes[0].axis("off")
axes[1].imshow(cv2.cvtColor(epi_res.depth_vis, cv2.COLOR_BGR2RGB)); axes[1].set_title("Stereo SGBM Disparity-Depth"); axes[1].axis("off")
plt.show()

# 5b. Homography / Bird's-Eye View (BEV)
bev_mapper = BirdEyeViewMapper(cfg)
bev_img = bev_mapper.warp_to_bev(sample, ests)
plt.figure(figsize=(5, 7))
plt.imshow(cv2.cvtColor(bev_img, cv2.COLOR_BGR2RGB))
plt.title("Bird's-Eye View (BEV) Homography Map")
plt.axis("off")
plt.show()

# 5c. Optical Flow Tracking Moving Cones
tracker = ConeOpticalFlowTracker()
seq = generate_moving_cone_sequence(cfg, num_frames=8)
for idx, (frame, anns) in enumerate(seq):
    cones = [d for d in detector.predict(frame) if d.class_name == "cone"]
    if not cones:
        cones = [Detection(0, "cone", 1.0, tuple(a["bbox_xyxy"])) for a in anns if a["class_name"] == "cone"]
    flow_vis, motions = tracker.update(frame, cones)
plt.figure(figsize=(10, 5))
plt.imshow(cv2.cvtColor(flow_vis, cv2.COLOR_BGR2RGB))
plt.title("Optical Flow: Moving Cone Trajectories & Velocity Vectors")
plt.axis("off")
plt.show()"""
        )
    )

    nb["cells"] = cells
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(out))
    return out


if __name__ == "__main__":
    p = build_notebook()
    print("Generated notebook:", p)
