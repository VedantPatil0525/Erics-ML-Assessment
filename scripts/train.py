"""YOLO11n transfer learning trainer for Google Colab CUDA GPU (Gate B)."""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
from pathlib import Path

import torch
import yaml
from robotvision import CLASS_NAMES
from ultralytics import YOLO


def print_accelerator_info() -> None:
    print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        try:
            out = subprocess.check_output(["nvidia-smi"], text=True)
            print(out.splitlines()[0:12])
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLO11n on 3-class robotics dataset.")
    parser.add_argument("--config", default="configs/train.yaml", help="Training config YAML")
    parser.add_argument("--data", default=None, help="Override dataset.yaml path")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--imgsz", type=int, default=None, help="Override imgsz")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size")
    parser.add_argument("--name", default=None, help="Override run name")
    parser.add_argument("--smoke", action="store_true", help="Run 1-epoch smoke verification")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    parser.add_argument("--drive-dir", default=None, help="Persistent Google Drive checkpoint folder")
    parser.add_argument(
        "--allow-cpu-smoke",
        action="store_true",
        help="Explicitly allow CPU execution for tiny smoke test only",
    )
    args = parser.parse_args()

    print_accelerator_info()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    if not torch.cuda.is_available() and not args.allow_cpu_smoke:
        raise RuntimeError(
            "CUDA GPU is required for full YOLO11n training (TPU is unsupported without PyTorch/XLA). "
            "Switch Colab Runtime -> Change runtime type -> GPU, or pass --allow-cpu-smoke for tiny CPU check."
        )

    device = "0" if torch.cuda.is_available() else "cpu"
    epochs = 1 if args.smoke else int(args.epochs or cfg.get("epochs", 30))
    imgsz = int(args.imgsz or cfg.get("imgsz", 640))
    batch = int(args.batch or cfg.get("batch", 16))
    data_yaml = args.data or cfg.get("data", "configs/dataset.yaml")
    run_name = args.name or ("smoke_check" if args.smoke else cfg.get("name", "robotvision_nano"))
    project = cfg.get("project", "runs")

    model = YOLO(cfg.get("model", "yolo11n.pt"))
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=int(cfg.get("workers", 2)),
        seed=int(cfg.get("seed", 42)),
        patience=int(cfg.get("patience", 8)),
        optimizer=cfg.get("optimizer", "auto"),
        amp=bool(cfg.get("amp", True)) and torch.cuda.is_available(),
        project=project,
        name=run_name,
        fliplr=float(cfg.get("fliplr", 0.5)),
        flipud=float(cfg.get("flipud", 0.0)),
        scale=float(cfg.get("scale", 0.5)),
        translate=float(cfg.get("translate", 0.1)),
        resume=args.resume,
        exist_ok=True,
    )

    save_dir = Path(getattr(results, "save_dir", Path(project) / run_name))
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = save_dir / "weights" / "last.pt"

    # Evaluate on val & locked test split
    best_model = YOLO(str(best_pt))
    conf_th = float(cfg.get("conf", 0.25))
    iou_th = float(cfg.get("iou", 0.45))

    rows = []
    for split in ("val", "test"):
        try:
            m = best_model.val(
                data=str(data_yaml),
                split=split,
                imgsz=imgsz,
                conf=conf_th,
                iou=iou_th,
                device=device,
                verbose=False,
            )
            box = m.box
            rows.append(
                {
                    "split": split,
                    "class": "ALL",
                    "precision": round(float(box.mp), 4),
                    "recall": round(float(box.mr), 4),
                    "map50": round(float(box.map50), 4),
                    "map50_95": round(float(box.map), 4),
                }
            )
            for idx, cname in enumerate(CLASS_NAMES):
                if idx < len(box.ap50):
                    rows.append(
                        {
                            "split": split,
                            "class": cname,
                            "precision": round(float(box.p[idx]), 4),
                            "recall": round(float(box.r[idx]), 4),
                            "map50": round(float(box.ap50[idx]), 4),
                            "map50_95": round(float(box.ap[idx]), 4),
                        }
                    )
        except Exception as exc:
            print(f"[Eval] Skipping {split}: {exc}")

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    with (reports_dir / "detection_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["split", "class", "precision", "recall", "map50", "map50_95"]
        )
        writer.writeheader()
        writer.writerows(rows)

    weights_dir = Path("weights")
    weights_dir.mkdir(exist_ok=True)
    shutil.copy2(best_pt, weights_dir / "best.pt")

    if args.drive_dir:
        dd = Path(args.drive_dir)
        dd.mkdir(parents=True, exist_ok=True)
        shutil.copytree(save_dir, dd / run_name, dirs_exist_ok=True)
        shutil.copy2(best_pt, dd / "best.pt")
        print(f"[Drive] Synced checkpoints & curves -> {dd}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
