"""Generate notebooks/01_train_evaluate_colab.ipynb for cloud GPU dataset curation & training."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def build_colab_notebook(out_path: str | Path = "notebooks/01_train_evaluate_colab.ipynb") -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# Robotics Object Detection, Metric Distance Estimation & Edge Optimization (Colab GPU)

**Cloud Execution Policy:**
- All dataset downloading (`ROADWork`, `BDD100K`, selective `COCO 2017`), curation, YOLO11n GPU training, and GPU benchmarking run **in Google Colab (`/content/datasets/`)** with persistent storage on **Google Drive**.
- Never uses TPU (PyTorch/Ultralytics CUDA GPU required). Fails clearly if GPU is unavailable.
- Never commits raw datasets or large checkpoints to Git."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Step 1: Verify Colab CUDA GPU, Disk, RAM & Mount Google Drive
import os, shutil, torch, psutil

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), (
    "GPU runtime required! Go to Runtime -> Change runtime type -> T4/L4/A100 GPU. "
    "(TPU is not supported for Ultralytics PyTorch training without XLA porting.)"
)
!nvidia-smi
total_gb, used_gb, free_gb = shutil.disk_usage("/content")
print(f"Colab /content disk free: {free_gb / 1e9:.1f} GB | RAM: {psutil.virtual_memory().total / 1e9:.1f} GB")

from google.colab import drive
try:
    drive.mount('/content/drive')
    DRIVE_ROOT = "/content/drive/MyDrive/erics_robotics_assessment"
except Exception as exc:
    print(f"Drive mount unavailable in IDE kernel ({exc}); using local /content backup folder.")
    DRIVE_ROOT = "/content/erics_robotics_assessment_backup"
os.makedirs(DRIVE_ROOT, exist_ok=True)
print("Persistent storage folder:", DRIVE_ROOT)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Step 2: Clone / Sync Repository & Install Colab Dependencies
REPO_URL = "https://github.com/VedantPatil0525/Erics-ML-Assessment.git"
REPO_DIR = "/content/Erics-ML-Assessment"

if not os.path.exists(REPO_DIR):
    !git clone {REPO_URL} {REPO_DIR}
else:
    !git -C {REPO_DIR} pull
%cd {REPO_DIR}

!pip -q install -r requirements-colab.txt
!pip -q install -e . --no-deps"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Step 3a: Inspect ROADWork HF Archives FIRST (annotations.zip 66.9MB + discovered_subsets_with_annotations.zip 1.78GB)
# Never downloads semantic segmentation, trajectory images, pathway annotations, or videos.
!python scripts/prepare_dataset.py --mode inspect --work-dir /content/datasets --reports-dir reports
!cat reports/roadwork_inspection.json | head -n 80"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Step 3b: Smoke-Test Dataset (~150 images) + Gate A Validation + 1-Epoch Smoke Train
!rm -rf /content/datasets/smoke_yolo
!python scripts/prepare_dataset.py --mode build --smoke --work-dir /content/datasets --output-dir /content/datasets/smoke_yolo --reports-dir reports/smoke
!python scripts/validate_dataset.py --data-dir /content/datasets/smoke_yolo
!python scripts/train.py --config configs/train.yaml --data /content/datasets/smoke_yolo/dataset.yaml --smoke --name smoke_check"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Step 4: Scale Up to Full Curated Dataset (~3,000 images: ROADWork + BDD100K + Selective COCO 2017 stop_sign)
# Add --include-discovered-images or --include-full-roadwork-images only if inspection shows discovered_subsets needs extra images.
!rm -rf /content/datasets/unified_yolo
!python scripts/prepare_dataset.py \\
    --mode build \\
    --work-dir /content/datasets \\
    --output-dir /content/datasets/unified_yolo \\
    --reports-dir reports \\
    --include-discovered-images \\
    --max-roadwork 1500 \\
    --max-coco 1000 \\
    --max-bdd-neg 500 \\
    --drive-archive {DRIVE_ROOT}/unified_yolo.tar.gz

!python scripts/validate_dataset.py --data-dir /content/datasets/unified_yolo
!cat reports/dataset_audit.md

# Delete raw downloaded zips in /content/datasets/raw to keep Colab disk clean
!rm -rf /content/datasets/raw /content/datasets/staged /content/datasets/extracted_anns"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Step 5: Full YOLO11n Transfer Learning (30 epochs, imgsz=640, AMP) + Drive Checkpoint Sync
!python scripts/train.py \\
    --config configs/train.yaml \\
    --data /content/datasets/unified_yolo/dataset.yaml \\
    --epochs 30 --imgsz 640 --batch 16 \\
    --drive-dir {DRIVE_ROOT}/checkpoints

!cat reports/detection_metrics.csv"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Step 6: Export ONNX FP32 + Static INT8 PTQ (Calibrated Strictly on Training Images) + Reduced-Res Fallback
!python scripts/export.py \\
    --weights weights/best.pt \\
    --train-images-dir /content/datasets/unified_yolo/images/train \\
    --output-dir weights \\
    --imgsz 640 --fallback-imgsz 416 --calib-count 200"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Step 7: Controlled CPU & CUDA GPU Benchmark on Same Colab Host (20 warmup, 100 frames, 3 repeats)
!python scripts/benchmark.py \\
    --images-dir /content/datasets/unified_yolo/images/test \\
    --data /content/datasets/unified_yolo/dataset.yaml \\
    --camera configs/camera.example.yaml \\
    --objects configs/objects.yaml \\
    --weights-pt weights/best.pt \\
    --onnx-fp32 weights/best_fp32_640.onnx \\
    --onnx-int8 weights/best_int8_static_640.onnx \\
    --onnx-small weights/best_fp32_416.onnx \\
    --warmup 20 --frames 100 --repeats 3 \\
    --reports-dir reports

!cat reports/benchmark.csv"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Step 8: Run CLI Inference on Sample Test Image & Sync Final Artifacts to Google Drive
import glob, shutil
sample_test = sorted(glob.glob("/content/datasets/unified_yolo/images/test/*"))[0]
!python -m robotvision.cli \\
    --source {sample_test} \\
    --weights weights/best.pt \\
    --camera configs/camera.example.yaml \\
    --objects configs/objects.yaml \\
    --device 0 --show-conf --output outputs/colab_demo

shutil.copytree("reports", f"{DRIVE_ROOT}/reports", dirs_exist_ok=True)
shutil.copytree("weights", f"{DRIVE_ROOT}/weights", dirs_exist_ok=True)
shutil.copytree("outputs", f"{DRIVE_ROOT}/outputs", dirs_exist_ok=True)
print("All weights, reports, and demo outputs persisted to Google Drive:", DRIVE_ROOT)"""
        )
    )

    nb["cells"] = cells
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(out))
    return out


if __name__ == "__main__":
    p = build_colab_notebook()
    print("Generated:", p)
