# Robotics Object Detection, Metric Distance Estimation & Edge Optimization

Perception prototype for detecting navigation-relevant objects (**cone**, **barrier**, **stop_sign**), estimating geometry-based distance in meters from the camera perspective, and evaluating edge deployment tradeoffs across PyTorch FP32, ONNX FP32, Static INT8 PTQ, and reduced-resolution variants.

> **Safety Notice:** This is a perception prototype for an engineering assessment, **not** a safety-certified collision avoidance or autonomous driving system.

---

## Architecture

```mermaid
flowchart LR
  A[ROADWork + BDD100K + Selective COCO] --> B[Audit, Deduplicate, 80:10:10 Split, Validate]
  B --> C[Colab CUDA GPU YOLO11n Fine-Tuning]
  C --> D[Best Checkpoint weights/best.pt]
  D --> E[ONNX FP32 + Static INT8 PTQ + 416 Fallback]
  F[Image / Video / Webcam] --> G[DetectorBackend]
  D --> G
  E --> G
  G --> H[Pinhole Geometry + Validity Checks]
  I[Camera Calibration + objects.yaml] --> H
  H --> J[Annotated Media + JSONL]
  D --> K[Controlled CPU/GPU Benchmark]
  E --> K
```

---

## Three-Class Contract

| Class ID | Name | Display Label | Definition & Policy |
|---:|---|---|---|
| `0` | `cone` | `Cone` | Traffic/safety cone including base. |
| `1` | `barrier` | `Barrier` | Portable roadwork barricades / physical road-blocking barriers (ordinary fences and guardrails excluded). |
| `2` | `stop_sign` | `Stop Sign` | Visible octagonal STOP sign face only (supporting pole excluded; generic `traffic sign` labels are **never** blindly renamed to `stop_sign`). |

---

## Dataset Strategy & Licenses (Cloud-Only Acquisition)

Raw multi-GB datasets are **not** stored locally or committed to Git. All downloading, curation, and splitting run in Google Colab (`/content/datasets/`) with persistent Google Drive archiving via `scripts/prepare_dataset.py`:

1. **ROADWork** (`https://huggingface.co/datasets/anuragxel/roadwork-dataset/tree/main`, `https://github.com/anuragxel/roadwork-dataset`)
   - **License:** Open Data Commons Attribution License v1.0 (`ODC-By 1.0`); third-party subsets retain original licenses.
   - **Selective acquisition:** Inspects `annotations.zip` (66.9 MB) and `discovered_subsets_with_annotations.zip` (1.78 GB) first; extracts cones, barricades/barriers, expanded `R1-1`/stop-sign annotations, and BDD100K-origin discovered images while **excluding** semantic segmentation masks, trajectory images, pathway annotations, and videos.
2. **BDD100K** (`https://github.com/bdd100k/bdd100k`, `https://huggingface.co/datasets/dgural/bdd100k`)
   - **License:** UC Berkeley / BAIR Non-Commercial Research & Educational License.
   - **Limitation & Usage:** Standard BDD100K 10-class 2D detection labels group all signs under `traffic sign` and omit `cone` and `barrier` classes. Used here via BDD100K-origin images in ROADWork discovered subsets and filtered negative background sampling (`no traffic sign`).
3. **COCO 2017 (`stop sign` only)** (`https://cocodataset.org/#download`)
   - **License:** Creative Commons Attribution 4.0 (`CC BY 4.0`).
   - **Selective acquisition:** Downloads `annotations_trainval2017.zip` and fetches **only** `stop sign` image URLs (~1,000 images), avoiding the 18 GB full COCO download.

Splits use MD5 + perceptual dHash deduplication and scene/group-aware **80:10:10** (`train:val:test`, `seed=42`).

---

## Repository Layout

```text
├── configs/
│   ├── dataset.yaml              # Unified 3-class YOLO contract (0: cone, 1: barrier, 2: stop_sign)
│   ├── train.yaml                # Colab GPU YOLO11n training hyperparameters
│   ├── camera.example.yaml       # Placeholder 720p intrinsics (replace via calibrate_camera.py)
│   └── objects.yaml              # Physical height priors + min/max bounds
├── notebooks/
│   └── 01_train_evaluate_colab.ipynb  # Complete Colab GPU curation, training, export & benchmark notebook
├── scripts/
│   ├── prepare_dataset.py        # ROADWork HF inspection, selective COCO/BDD100K curation, 80:10:10 split
│   ├── validate_dataset.py       # Gate A integrity, bounds, and cross-split leakage checker
│   ├── train.py                  # Gate B Colab GPU YOLO11n trainer + Drive sync + test metrics
│   ├── calibrate_camera.py       # OpenCV chessboard or reference-object calibration
│   ├── evaluate_distance.py      # Distance MAE/RMSE/MAPE evaluation & plots
│   ├── export.py                 # ONNX FP32, train-calibrated Static INT8 PTQ, 416 fallback + parity
│   └── benchmark.py              # Controlled CPU & GPU FPS/latency/mAP benchmarking
├── src/robotvision/
│   ├── config.py                 # CameraCalibration & ObjectsCatalog dataclasses
│   ├── detector.py               # DetectorBackend (.pt + ONNX Runtime with CUDA provider check)
│   ├── geometry.py               # Pinhole/ground-plane distance, validity checks, calibration, BEV homography
│   ├── annotate.py               # Bounding-box + "Cone, 1.5 m" / "~1.5 m" / "Distance N/A" overlays
│   ├── pipeline.py               # Image, video, and webcam pipeline + JSONL writer
│   └── cli.py                    # python -m robotvision.cli
├── reports/                      # Audit, detection, distance, and benchmark CSV/MD outputs
├── weights/MANIFEST.md           # Checksums & retrieval commands for large checkpoints (excluded from Git)
└── tests/test_robotvision.py     # Unit & integration pytest suite
```

---

## Setup

### Local (Windows / Linux CPU Evaluation & Inference)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps
python -m pytest -v
```

### Google Colab (GPU Training, Dataset Curation & Benchmarking)
Open [`notebooks/01_train_evaluate_colab.ipynb`](notebooks/01_train_evaluate_colab.ipynb) in Google Colab with a **GPU runtime** (T4 / L4 / A100 — TPU is not supported without PyTorch/XLA porting) and run the cells sequentially.

---

## CLI Usage

```bash
# Image inference
python -m robotvision.cli --source sample.jpg --weights weights/best.pt --camera configs/camera.example.yaml --objects configs/objects.yaml --device cpu --output outputs/image

# Recorded video inference (writes annotated MP4 + JSONL + measured processing FPS)
python -m robotvision.cli --source sample.mp4 --weights weights/best.pt --camera configs/camera.example.yaml --objects configs/objects.yaml --device cpu --output outputs/video

# Live webcam stream
python -m robotvision.cli --source 0 --weights weights/best.pt --camera configs/camera.example.yaml --objects configs/objects.yaml --device cpu --show
```

### Camera Calibration & Distance Limitations
- Run `python scripts/calibrate_camera.py --mode chessboard --images-dir <dir> --cols 9 --rows 6 --square-m 0.025 --output configs/camera.calibrated.yaml` on 10–20 checkerboard views before claiming metric accuracy.
- When `calibrated: false` or object dimensions are assumed (`assumed: true`), distances are prefixed with `~` (e.g. `Cone, ~1.5 m`), or return `Distance N/A` (`null` in JSONL) if `--strict-calibrated` is enabled, boxes are `< 12 px`, or vertical frame-edge truncation occurs.
- Never reuse one camera's intrinsics across uncalibrated footage (such as arbitrary BDD100K/ROADWork web images).

---

## Optimization & Benchmarking Commands

```bash
# 1. Export ONNX FP32, train-calibrated Static INT8 PTQ (100-300 train images), and 416px fallback
python scripts/export.py --weights weights/best.pt --train-images-dir /content/datasets/unified_yolo/images/train --output-dir weights

# 2. Run controlled CPU & CUDA GPU benchmark (20 warmup, 100 timed frames, 3 repeats)
python scripts/benchmark.py --images-dir /content/datasets/unified_yolo/images/test --data /content/datasets/unified_yolo/dataset.yaml --reports-dir reports
```

---

## Licensing Notes

- **Code in this repository:** Assessment prototype code.
- **Ultralytics YOLO11:** Ultralytics is licensed under **AGPL-3.0** for open-source use (an Ultralytics Enterprise license is required for commercial closed-source deployment).
- **Datasets:** ROADWork (`ODC-By 1.0`), BDD100K (`UC Berkeley Non-Commercial`), and COCO 2017 (`CC BY 4.0`) remain governed by their respective upstream licenses.
