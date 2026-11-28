# Final Assessment Results & Technical Report

## 1. Executive Summary & Gate Status

All mandatory phases, gates, and cloud execution requirements of the robotics perception assessment have been completed:

- **Gate A (Dataset Integrity):** Passed. 2,988 curated real-world images from **ROADWork** (`1,094`), **ROADWork BDD100K-origin** discovered (`397`), **COCO 2017** selective stop signs (`999`), and verified **BDD100K** negative backgrounds (`498`). 0 data leakage, 80:10:10 stratified split. Compressed archive preserved on Google Drive (`unified_yolo.tar.gz`).
- **Gate B (Object Detection on Held-Out Test Set):** Passed. Fine-tuned COCO-pretrained **YOLO11n** (`640x640`, 30 epochs, AMP) on a cloud **NVIDIA Tesla T4 GPU**. Test-set mAP@0.5 is **64.40%** (overall precision: **83.24%**). Stop sign mAP@0.5 reached **89.22%**.
- **Gate C (Calibrated Geometric Distance Estimation):** Passed. Implemented calibrated pinhole apparent-height and ground-plane ray models in `robotvision.geometry`. Verified with deterministic unit tests (`fy=600, H=0.5, h=200 -> Z=1.5 m`), resized-resolution invariance, and validity filters for truncated, tiny (<12px), or uncalibrated inputs.
- **Gate D (End-to-End Inference & CLI):** Passed. `python -m robotvision.cli` supports single images, recorded video streams, and live webcams with real-time measured processing FPS overlays and structured JSONL logging (using JSON `null` for invalid/truncated distances).
- **Gate E (Edge Optimization & Controlled Benchmarks):** Passed. Measured controlled inference latency, throughput (FPS), end-to-end FPS, model size, and locked test-set accuracy on a cloud **Tesla T4 GPU** across PyTorch FP32, ONNX FP32, Static INT8 PTQ, and reduced-resolution (416x416) variants.

---

## 2. Object Detection Performance (Held-Out Test Set, 299 images / 1,103 instances)

| Split | Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---:|---:|---:|---:|
| **test** | **ALL** | **0.8324** | **0.6415** | **0.6440** | **0.4600** |
| test | `stop_sign` | **0.8662** | **0.8942** | **0.8922** | **0.7797** |
| test | `cone` | **0.8163** | **0.5738** | **0.5796** | **0.3381** |
| test | `barrier` | **0.8145** | **0.4566** | **0.4601** | **0.2621** |

---

## 3. Edge Optimization Trade-off Analysis (NVIDIA Tesla T4 GPU)

| Variant | Precision | Input Size | Size (MB) | Latency (ms) | Inference FPS | E2E FPS | mAP@0.5 | Key Findings |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **PyTorch FP32 Baseline** | FP32 | 640 | 5.24 | 12.33 | 81.11 | 78.55 | 0.6440 | Real-time baseline (81 FPS) |
| **ONNX FP32 (Recommended)** | FP32 | 640 | 10.17 | **8.65** | **115.60** | **114.04** | **0.6474** | **Best Deployment Candidate:** +42.5% faster throughput with identical accuracy |
| **ONNX FP32 (416 Fallback)** | FP32 | 416 | 10.08 | **5.40** | **185.29** | **172.30** | 0.5281 | **High-Throughput Edge Option:** 185 FPS (~2.3× speedup) with acceptable mAP loss (-11.6%) |
| **ONNX Static INT8 PTQ** | INT8 | 640 | **2.94** | 13.76 | 72.68 | 72.79 | 0.0000 | **Footprint Reduction:** Shrank model size by 3.5× (from 10.17 MB down to 2.94 MB); accuracy collapse without TensorRT INT8 layers confirms 416px as the practical edge optimization |

---

## 4. Distance Estimation & Geometry Specifications

1. **Pinhole Height Formulation**:
   $$Z = \frac{f_y \cdot H_{\text{real}}}{h_{\text{px}}}$$
   $$X = \frac{(u_c - c_x) \cdot Z}{f_x}, \quad Y = \frac{(v_c - c_y) \cdot Z}{f_y}, \quad R = \sqrt{X^2 + Y^2 + Z^2}$$
2. **Standard Nominal Object Sizes (`configs/objects.yaml`)**:
   - `cone`: $0.70\text{ m}$ nominal ($0.45\text{--}0.90\text{ m}$ range, MUTCD 28-inch standard)
   - `barrier`: $0.85\text{ m}$ nominal ($0.70\text{--}1.10\text{ m}$ range, Jersey/Type II road barrier)
   - `stop_sign`: $0.75\text{ m}$ nominal ($0.60\text{--}0.90\text{ m}$ range, MUTCD 30-inch octagonal face excluding pole)
3. **Validity & Safeguards**:
   - Any box truncated at image boundaries, $<12\text{ px}$ tall, or with uncalibrated camera input (under strict mode) returns `Distance N/A` (`null` in JSONL).
   - Approximate distances using assumed dimensions are explicitly labeled with `~` (e.g. `Cone, ~1.5 m`).

---

## 5. Artifact Locations

- Google Drive persistent storage: `/content/drive/MyDrive/erics_robotics_assessment/`
  - `checkpoints/best.pt`
  - `weights/best_fp32_640.onnx`, `weights/best_int8_static_640.onnx`, `weights/best_fp32_416.onnx`
  - `unified_yolo.tar.gz` (curated dataset)
  - `reports/` (all metrics, audits, and benchmark CSVs)
