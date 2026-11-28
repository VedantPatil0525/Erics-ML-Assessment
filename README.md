# Object Detection + Geometric Distance Estimation for Robotics Navigation

Modular perception pipeline for detecting navigation-relevant obstacles (**cones**, **barriers**, **stop signs**), estimating their metric distance from the robot's camera perspective, optimizing models for edge deployment, and demonstrating extra-credit 3D geometry & motion tracking modules.

---

## Project Structure

```text
├── configs/
│   ├── camera_intrinsics.yaml      # Calibrated pinhole intrinsics, mounting height/pitch, real object sizes
│   └── dataset.yaml                # YOLO 3-class schema (0: cone, 1: barrier, 2: stop_sign)
├── notebooks/
│   └── robotics_assessment_colab.ipynb  # Sequential Google Colab notebook (T4/L4/A100 GPU + CPU vs GPU FPS)
├── scripts/
│   └── build_colab_notebook.py     # Reproducible generator for the Colab notebook
├── src/
│   ├── config.py                   # Typed configuration dataclasses & YAML loaders
│   ├── datasets/
│   │   ├── bdd100k.py              # BDD100K 10-class JSON & 40-class segmentation -> YOLO converter
│   │   └── synthetic_scenes.py     # Perspective-projected navigation scenes with 3D ground-truth depths
│   ├── detection/
│   │   ├── trainer.py              # Transfer learning trainer (YOLO11n / YOLOv8n / YOLOv8s)
│   │   └── predictor.py            # Unified PyTorch (.pt) + ONNX Runtime (.onnx) inference wrapper
│   ├── distance/
│   │   ├── estimator.py            # Pinhole apparent-height + ground-plane ray distance estimation
│   │   └── visualizer.py           # Spec-compliant annotation formatter ("Cone, 1.5m", "Stop Sign, 3.2m")
│   ├── optimization/
│   │   ├── prune_quantize.py       # L1 magnitude pruning, ONNX FP32 export, INT8 dynamic & static quantization
│   │   └── benchmark.py            # CPU & CUDA GPU latency / FPS / footprint benchmarking
│   ├── geometry/                   # Optional Extra-Credit Modules
│   │   ├── epipolar.py             # Disparity–depth derivation (Z = fB/d), Fundamental matrix & StereoSGBM
│   │   ├── bev_homography.py       # Ground-plane homography -> Bird's-Eye View (BEV) occupancy map
│   │   └── optical_flow.py         # Sparse Lucas-Kanade + Dense Farneback moving-cone tracker
│   └── pipeline.py                 # End-to-end sequential runner (Steps 1–5)
└── tests/
    └── test_assessment.py          # Pytest unit & integration tests
```

---

## 1. Dataset Strategy & BDD100K Taxonomy Notes

- **BDD100K Support (`src/datasets/bdd100k.py`)**:
  - Standard BDD100K 10-class 2D bounding-box JSON labels (`pedestrian`, `rider`, `car`, `truck`, `bus`, `train`, `motorcycle`, `bicycle`, `traffic light`, `traffic sign`) provide `traffic sign` boxes, whereas `traffic cone` and `barrier` are **not** separate 10-class detection categories (they appear in BDD100K's 40-class semantic/instance segmentation masks or supplementary datasets like Roboflow / Open Images).
  - `BDD100KConverter` parses both BDD100K 2D detection JSON (`box2d`) and segmentation masks (extracting connected-component boxes) into YOLO `.txt` labels.
- **Calibrated Navigation Dataset (`src/datasets/synthetic_scenes.py`)**:
  - Generates perspective-projected `1280×720` road scenes containing `cone`, `barrier`, and `stop_sign` instances with exact 3D `(X, Y, Z)` ground truth so detection mAP and monocular distance error can be evaluated deterministically out of the box.

---

## 2. Object Detection (Transfer Learning)

Fine-tunes pretrained `YOLO11n` (with frozen initial backbone layers, `freeze=10`) and compares against `YOLOv8n` on the 3 navigation classes (`cone`, `barrier`, `stop_sign`):

- **YOLO11n (6 epochs, `imgsz=320`, local CPU `AMD Ryzen 5 5500U`)**:
  - `mAP@0.5`: **0.8036**
  - `mAP@0.5:0.95`: **0.5676**
  - `Precision`: **0.8285**, `Recall`: **0.8002**
- **YOLOv8n comparison (4 epochs, `imgsz=320`)**:
  - `mAP@0.5`: **0.799**, `mAP@0.5:0.95`: **0.503**

*(For full 25+ epoch GPU training at `640×640` and GPU vs CPU FPS measurements, open `notebooks/robotics_assessment_colab.ipynb` in Google Colab.)*

---

## 3. Geometric Distance Estimation

`src/distance/estimator.py` implements two complementary monocular geometry models using calibrated intrinsics `(fx, fy, cx, cy)`, camera mounting height `H_cam = 1.25 m`, and downward tilt `theta = 2.0 deg`:

1. **Pinhole Apparent-Height Model**:
   $$Z_{\text{height}} = \frac{f_y \cdot H_{\text{real}}}{h_{\text{px}}}$$
   using physical height priors (`cone: 0.70 m`, `barrier: 0.85 m`, `stop_sign: 0.75 m`).
2. **Ground-Plane Ray Intersection Model** (for ground-resting cones & barriers):
   $$Z_{\text{ground}} = \frac{H_{\text{cam}}}{\tan\left(\theta + \arctan\left(\frac{v_{\text{bot}} - c_y}{f_y}\right)\right)}$$
3. **3D Radial Distance**:
   $$X = Z \cdot \frac{u_c - c_x}{f_x}, \qquad D = \sqrt{X^2 + Z^2}$$

- **Measured Accuracy (24 test frames, 69 matched objects)**:
  - Mean Absolute Error (MAE): **0.615 m**
  - Mean Relative Error: **4.88%**
- **Annotation Format**: `Cone, 17.3m`, `Barrier, 12.9m`, `Stop Sign, 3.2m` (implemented in `src/distance/visualizer.py`).

![Annotated Detection and Distance Estimation](docs/images/annotated_scene.jpg)

---

## 4. Edge Optimization & Before-vs-After Benchmarks

Measured locally on **CPU** (`AMD Ryzen 5 5500U`, `imgsz=320`, 12 test frames × 2 repeats):

| Variant | Device | Size (MB) | Latency (ms) | FPS | Avg Detections |
|---|---|---:|---:|---:|---:|
| Baseline (.pt) | cpu | 5.21 | 24.20 | 41.32 | 3.08 |
| Backbone (yolov8n) | cpu | 6.16 | 22.16 | 45.13 | 3.58 |
| Pruned 15% (.pt) | cpu | 5.23 | 24.21 | 41.30 | 6.08 |
| ONNX FP32 | cpu | 10.01 | 15.41 | **64.88** | 3.08 |
| ONNX INT8 Dynamic | cpu | **2.75** | 32.71 | 30.57 | 2.83 |
| ONNX INT8 Static (QDQ) | cpu | 2.88 | 16.95 | **59.01** | 1.25 |

Key takeaways:
- **ONNX FP32** boosts CPU throughput from **41.32 FPS → 64.88 FPS** (+57% speedup) with identical detection behavior.
- **INT8 Quantization** shrinks the ONNX model from **10.01 MB → 2.75–2.88 MB** (~3.5× smaller footprint), with Static QDQ maintaining **59.01 FPS** on CPU.
- **L1 Unstructured Pruning** achieves **15% Conv2d weight sparsity** (`0.00% → 15.00%`); note that unrecovered unstructured sparsity requires sparse kernels (or structured channel pruning + brief fine-tuning) for wall-clock speedup on standard dense CPU/GPU runtimes.
- **GPU vs. CPU FPS**: This local machine does not have a CUDA GPU (`nvidia-smi` unavailable). Running `notebooks/robotics_assessment_colab.ipynb` or `python -m src.pipeline` on a CUDA machine automatically records both CPU and GPU FPS side by side.

![CPU FPS and Model Footprint Benchmark](docs/images/benchmark_comparison.png)

---

## 5. Optional Extra-Credit Modules

1. **Epipolar Geometry (`src/geometry/epipolar.py`)**:
   - Derives $Z = \frac{f \cdot B}{d}$, estimates the Fundamental matrix $F$ via ORB + RANSAC (`200` inliers on the stereo test pair), renders epipolar lines across left/right views, and computes dense depth via `StereoSGBM`.
2. **Homography / Bird's-Eye View (`src/geometry/bev_homography.py`)**:
   - Computes the 3×3 ground-plane perspective transform $H$ and warps front-camera views + detected obstacle coordinates into a metric top-down occupancy map.
3. **Optical Flow (`src/geometry/optical_flow.py`)**:
   - Tracks moving cones across video frames using persistent nearest-center track IDs + Pyramidal Lucas-Kanade sparse flow blended with dense Farnebäck flow.

| Epipolar Geometry | Bird's-Eye View (BEV) | Moving-Cone Optical Flow |
|---|---|---|
| ![Epipolar Lines](docs/images/epipolar_lines.jpg) | ![BEV Homography](docs/images/bev_homography.jpg) | ![Optical Flow](docs/images/optical_flow.jpg) |

---

## Quickstart

```powershell
# 1. Activate environment (or install via pip install -r requirements.txt)
.venv\Scripts\activate

# 2. Run unit & integration tests
python -m pytest -v

# 3. Run the complete sequential pipeline
python -m src.pipeline --epochs 6 --imgsz 320 --backbone assets/yolo11n.pt --compare-backbone assets/yolov8n.pt
```
