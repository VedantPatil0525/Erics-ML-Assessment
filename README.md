<p align="center">
  <h1 align="center">🤖 Robotics Perception — Object Detection, Distance Estimation & Edge Optimization</h1>
  <p align="center">
    <strong>YOLO11n · Pinhole Geometry · ONNX Runtime · Tesla T4 Benchmarks</strong>
  </p>
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
    <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/ONNX_Runtime-1.x-005CED?logo=onnx&logoColor=white" alt="ONNX Runtime">
    <img src="https://img.shields.io/badge/Ultralytics-YOLO11n-00FFFF?logo=ultralytics" alt="YOLO11n">
    <img src="https://img.shields.io/badge/License-Assessment_Prototype-orange" alt="License">
  </p>
</p>

---

<p align="center">
  <strong>Vedant Ganpat Patil</strong><br>
  📧 <a href="mailto:vedpatil1432@gmail.com">vedpatil1432@gmail.com</a> · 📱 +91 8788241496
</p>

---

> **⚠️ Safety Notice:** This is a perception prototype built for an engineering assessment. It is **not** a safety-certified collision avoidance or autonomous driving system.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [System Architecture](#-system-architecture)
- [Detection Classes](#-detection-classes)
- [Results at a Glance](#-results-at-a-glance)
- [Dataset Strategy](#-dataset-strategy)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [CLI Usage](#-cli-usage)
- [Distance Estimation](#-distance-estimation)
- [Edge Optimization & Benchmarks](#-edge-optimization--benchmarks)
- [Licenses](#-licenses)

---

## 🔍 Overview

A complete perception pipeline for robotics navigation that:

1. **Detects** three classes of navigation-relevant obstacles — cones, barriers, and stop signs — using a fine-tuned **YOLO11n** model.
2. **Estimates metric distance** (in meters) from the camera to each detected object using calibrated **pinhole geometry**.
3. **Optimizes for edge deployment** with ONNX FP32, Static INT8 quantization, and reduced-resolution exports — benchmarked on an **NVIDIA Tesla T4 GPU**.

The entire training pipeline runs in **Google Colab** with zero local GPU requirements. All datasets are curated from public sources (ROADWork, BDD100K, COCO 2017) with rigorous deduplication and leakage-free splitting.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    subgraph Data["☁️ Cloud Data Pipeline"]
        A["ROADWork\n+ BDD100K\n+ COCO Stop Signs"] --> B["Audit &\nDeduplicate"]
        B --> C["80 : 10 : 10\nStratified Split"]
    end

    subgraph Train["🔥 Colab GPU Training"]
        C --> D["YOLO11n\nFine-Tuning"]
        D --> E["best.pt\nCheckpoint"]
    end

    subgraph Export["📦 Model Export"]
        E --> F1["ONNX FP32\n640×640"]
        E --> F2["Static INT8 PTQ\n640×640"]
        E --> F3["ONNX FP32\n416×416"]
    end

    subgraph Inference["🚀 Inference Pipeline"]
        G["Image / Video\n/ Webcam"] --> H["DetectorBackend\n.pt or .onnx"]
        H --> I["Pinhole Geometry\n+ Validity Checks"]
        J["Camera YAML\n+ objects.yaml"] --> I
        I --> K["Annotated Output\n+ JSONL Logs"]
    end

    E --> H
    F1 --> H
```

---

## 🎯 Detection Classes

| ID | Class | Label | Description |
|:--:|-------|-------|-------------|
| `0` | `cone` | Cone | Traffic / safety cone, including base |
| `1` | `barrier` | Barrier | Portable roadwork barricades and physical road-blocking barriers *(guardrails excluded)* |
| `2` | `stop_sign` | Stop Sign | Visible octagonal STOP sign face only *(pole excluded; generic "traffic sign" labels are never blindly converted)* |

---

## 📊 Results at a Glance

### Detection Performance — Held-Out Test Set (299 images · 1,103 instances)

| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|-------|:---------:|:------:|:-------:|:------------:|
| **All** | **83.2%** | **64.2%** | **64.4%** | **46.0%** |
| Cone | 81.6% | 57.4% | 58.0% | 33.8% |
| Barrier | 81.5% | 45.7% | 46.0% | 26.2% |
| Stop Sign | 86.6% | 89.4% | **89.2%** | 78.0% |

### GPU Benchmarks — NVIDIA Tesla T4

| Variant | Precision | Input | Size | Latency | FPS | mAP@0.5 | Recommendation |
|---------|:---------:|:-----:|:----:|:-------:|:---:|:-------:|----------------|
| PyTorch FP32 | FP32 | 640 | 5.2 MB | 12.3 ms | **81** | 64.4% | Baseline |
| **ONNX FP32** | **FP32** | **640** | **10.2 MB** | **8.7 ms** | **116** | **64.7%** | **✅ Best overall** |
| ONNX FP32 (416) | FP32 | 416 | 10.1 MB | 5.4 ms | **185** | 52.8% | High-speed edge |
| Static INT8 PTQ | INT8 | 640 | 2.9 MB | 13.8 ms | 73 | — | Size reduction only* |

> \* INT8 accuracy collapses without TensorRT QDQ layers. The 416×416 variant is the practical high-speed alternative.

### CPU Benchmarks — Intel Xeon @ 2.00 GHz (Colab)

| Variant | Precision | Input | Latency | FPS | mAP@0.5 |
|---------|:---------:|:-----:|:-------:|:---:|:-------:|
| PyTorch FP32 | FP32 | 640 | 87.2 ms | **11.5** | 64.4% |
| ONNX FP32 | FP32 | 640 | 113.6 ms | **8.8** | 64.7% |

### CPU vs GPU Speedup

| Variant | CPU FPS | GPU FPS | Speedup |
|---------|:-------:|:-------:|:-------:|
| PyTorch FP32 | 11.5 | 81.1 | **7.1×** |
| ONNX FP32 | 8.8 | 115.6 | **13.1×** |

> The Tesla T4 GPU delivers a **7–13× speedup** over a server-class Xeon CPU. ONNX Runtime benefits disproportionately from GPU acceleration due to its optimized CUDA execution provider, achieving the largest absolute throughput (116 FPS) and the largest relative speedup (13.1×).

---

## 📂 Dataset Strategy

All datasets are downloaded and curated **in the cloud** via Google Colab. Raw multi-GB data is never stored locally or committed to Git.

| Source | Images Used | License | Acquisition Method |
|--------|:-----------:|---------|-------------------|
| **[ROADWork](https://huggingface.co/datasets/anuragxel/roadwork-dataset)** | 1,491 | ODC-By 1.0 | Selective extraction of cones, barriers, stop signs, and BDD100K-origin subsets |
| **[COCO 2017](https://cocodataset.org)** | 999 | CC BY 4.0 | `stop sign` class only (~1K images; avoids full 18 GB download) |
| **[BDD100K](https://huggingface.co/datasets/dgural/bdd100k)** | 498 | UC Berkeley Non-Commercial | Negative backgrounds only (no `traffic sign` present) |
| **Total** | **2,988** | — | MD5 + perceptual dHash deduplicated · 80:10:10 stratified split (seed 42) |

<details>
<summary><strong>Why not use BDD100K labels directly?</strong></summary>

> Standard BDD100K 10-class labels group **all** road signs under a single `traffic sign` class and completely lack `cone` and `barrier` categories. Blindly remapping `traffic sign → stop_sign` would corrupt label integrity. Instead, we use BDD100K images only through ROADWork's re-annotated discovered subsets and as verified negative backgrounds.
</details>

---

## 🗂️ Project Structure

```text
.
├── configs/
│   ├── camera.example.yaml         # Pinhole intrinsics template (720p)
│   ├── dataset.yaml                # 3-class YOLO contract
│   ├── objects.yaml                # Physical object dimensions (meters)
│   └── train.yaml                  # Training hyperparameters
│
├── notebooks/
│   └── 01_train_evaluate_colab.ipynb   # End-to-end Colab notebook (executed)
│
├── scripts/
│   ├── prepare_dataset.py          # Multi-source curation & splitting
│   ├── validate_dataset.py         # Integrity & leakage verification
│   ├── train.py                    # YOLO11n fine-tuning (Colab GPU)
│   ├── export.py                   # ONNX + INT8 + 416 export
│   ├── benchmark.py                # Controlled FPS / latency benchmarking
│   ├── calibrate_camera.py         # OpenCV chessboard calibration
│   └── evaluate_distance.py        # Distance MAE / RMSE evaluation
│
├── src/robotvision/                # Core Python package
│   ├── config.py                   # Camera & object config schemas
│   ├── detector.py                 # Unified .pt / .onnx inference backend
│   ├── geometry.py                 # Pinhole distance + ground-plane geometry
│   ├── annotate.py                 # Visual overlays ("Cone, 1.5 m")
│   ├── pipeline.py                 # Image / video / webcam pipeline
│   └── cli.py                      # Command-line interface
│
├── reports/
│   ├── detection_metrics.csv       # Per-class precision / recall / mAP
│   ├── benchmark.csv               # FPS, latency, model size comparisons
│   └── results.md                  # Full technical assessment report
│
├── tests/
│   └── test_robotvision.py         # 7 unit & integration tests
│
├── weights/
│   └── MANIFEST.md                 # Retrieval instructions for model files
│
├── pyproject.toml                  # Package configuration
├── requirements.txt                # Core dependencies
├── requirements-colab.txt          # Colab GPU dependencies
└── requirements-edge.txt           # Minimal edge inference dependencies
```

---

## 🚀 Getting Started

### Prerequisites

- Python ≥ 3.11
- (Optional) NVIDIA GPU with CUDA for local inference acceleration

### Local Setup — CPU Inference & Testing

```bash
# 1. Clone the repository
git clone https://github.com/VedantPatil0525/Erics-ML-Assessment.git
cd Erics-ML-Assessment

# 2. Create a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
pip install -e . --no-deps

# 4. Run the test suite
python -m pytest -v
```

> **Expected output:** 6 passed, 1 skipped *(integration smoke test skips gracefully when model weights are not present locally)*.

### Cloud Training — Google Colab GPU

1. Open [`notebooks/01_train_evaluate_colab.ipynb`](notebooks/01_train_evaluate_colab.ipynb) in **Google Colab**
2. Select a **GPU runtime** (T4 / L4 / A100)
3. Run all cells sequentially — the notebook handles dataset download, training, export, and benchmarking end-to-end

> ⚠️ **TPU is not supported** without PyTorch/XLA porting. Use a CUDA GPU runtime.

---

## 💻 CLI Usage

After installing the package and placing model weights in `weights/`:

```bash
# Single image
python -m robotvision.cli \
    --source sample.jpg \
    --weights weights/best.pt \
    --camera configs/camera.example.yaml \
    --objects configs/objects.yaml \
    --device cpu \
    --output outputs/demo

# Video file (produces annotated MP4 + JSONL detections + processing FPS overlay)
python -m robotvision.cli \
    --source sample.mp4 \
    --weights weights/best.pt \
    --camera configs/camera.example.yaml \
    --objects configs/objects.yaml \
    --device cpu \
    --output outputs/video

# Live webcam
python -m robotvision.cli \
    --source 0 \
    --weights weights/best.pt \
    --camera configs/camera.example.yaml \
    --objects configs/objects.yaml \
    --device cpu \
    --show
```

---

## 📐 Distance Estimation

The pipeline estimates metric distance using the **pinhole camera model**:

$$Z = \frac{f_y \times H_{\text{real}}}{h_{\text{px}}}$$

Where `f_y` is the focal length in pixels, `H_real` is the known physical height of the object, and `h_px` is the detected bounding box height in pixels.

### Object Dimension Priors

| Object | Nominal Height | Range | Standard |
|--------|:--------------:|:-----:|----------|
| Cone | 0.70 m | 0.45 – 0.90 m | MUTCD 28-inch traffic cone |
| Barrier | 0.85 m | 0.70 – 1.10 m | Jersey / Type II road barrier |
| Stop Sign | 0.75 m | 0.60 – 0.90 m | MUTCD 30-inch octagonal face |

### Safety Guardrails

| Condition | Output |
|-----------|--------|
| Camera is uncalibrated (`calibrated: false`) | Distance prefixed with `~` (e.g., *"Cone, ~1.5 m"*) |
| `--strict-calibrated` mode + uncalibrated camera | Returns `Distance N/A` (`null` in JSONL) |
| Bounding box < 12 px tall | Returns `Distance N/A` |
| Box truncated at frame edge | Returns `Distance N/A` |

### Camera Calibration

For accurate metric distances, calibrate your camera before deployment:

```bash
python scripts/calibrate_camera.py \
    --mode chessboard \
    --images-dir <checkerboard_images> \
    --cols 9 --rows 6 \
    --square-m 0.025 \
    --output configs/camera.calibrated.yaml
```

> ⚠️ Never reuse one camera's intrinsics across different, uncalibrated footage.

---

## ⚡ Edge Optimization & Benchmarks

### Export Models

```bash
python scripts/export.py \
    --weights weights/best.pt \
    --train-images-dir /content/datasets/unified_yolo/images/train \
    --output-dir weights
```

This produces three ONNX variants:
- **FP32 640×640** — maximum accuracy
- **Static INT8 PTQ 640×640** — 3.5× smaller footprint (requires TensorRT for full accuracy)
- **FP32 416×416** — 2.3× faster throughput with acceptable accuracy trade-off

### Run Benchmarks

```bash
python scripts/benchmark.py \
    --images-dir /content/datasets/unified_yolo/images/test \
    --data /content/datasets/unified_yolo/dataset.yaml \
    --reports-dir reports
```

### Measured Results (Tesla T4 · 20 warmup · 100 frames · 3 repeats)

```
┌────────────────────────┬───────────┬───────────┬─────────┬─────────┬─────────┐
│ Variant                │ Precision │ Size (MB) │ Latency │   FPS   │ mAP@0.5 │
├────────────────────────┼───────────┼───────────┼─────────┼─────────┼─────────┤
│ PyTorch FP32 Baseline  │   FP32    │   5.24    │ 12.3 ms │   81.1  │  64.4%  │
│ ONNX FP32 ✅           │   FP32    │  10.17    │  8.7 ms │  115.6  │  64.7%  │
│ ONNX FP32 (416)        │   FP32    │  10.08    │  5.4 ms │  185.3  │  52.8%  │
│ Static INT8 PTQ        │   INT8    │   2.94    │ 13.8 ms │   72.7  │   —     │
└────────────────────────┴───────────┴───────────┴─────────┴─────────┴─────────┘
```

**Key Takeaway:** ONNX FP32 at 640×640 is the **recommended deployment format** — it delivers **42.5% faster throughput** than PyTorch with matching accuracy. For high-speed edge scenarios, the 416×416 variant achieves **185 FPS** with an acceptable 11.6% mAP reduction.

---

## 📄 Licenses

| Component | License |
|-----------|---------|
| This repository | Assessment prototype |
| Ultralytics YOLO11 | AGPL-3.0 *(Enterprise license required for commercial closed-source use)* |
| ROADWork dataset | Open Data Commons Attribution (ODC-By 1.0) |
| BDD100K dataset | UC Berkeley Non-Commercial Research & Educational |
| COCO 2017 dataset | Creative Commons Attribution 4.0 (CC BY 4.0) |

---

<p align="center">
  Built with 🧠 for the Robotics Perception Engineering Assessment
</p>
