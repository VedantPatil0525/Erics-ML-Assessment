"""Controlled CPU/GPU latency, FPS, e2e FPS, and locked test-set mAP benchmarking (Phase E)."""

from __future__ import annotations

import argparse
import csv
import os
import platform
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
from robotvision.config import CameraCalibration, ObjectsCatalog
from robotvision.detector import DetectorBackend
from robotvision.pipeline import PerceptionPipeline
from ultralytics import YOLO

CSV_FIELDS = [
    "variant",
    "device",
    "hardware",
    "backend",
    "provider",
    "precision",
    "imgsz",
    "batch",
    "threads",
    "frames",
    "warmup",
    "repeat",
    "model_mb",
    "mean_ms",
    "p50_ms",
    "p95_ms",
    "fps",
    "e2e_fps",
    "map50",
    "map50_95",
    "notes",
]


def _hardware_label(device: str) -> str:
    if device != "cpu" and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return f"{platform.processor() or platform.machine()} ({os.cpu_count()} threads)"


def _eval_map(weights_path: Path, data_yaml: Optional[str], imgsz: int, device: str) -> Tuple[Optional[float], Optional[float]]:
    if not data_yaml or not Path(data_yaml).exists():
        return None, None
    try:
        model = YOLO(str(weights_path))
        m = model.val(data=str(data_yaml), split="test", imgsz=imgsz, conf=0.25, iou=0.45, device=device, verbose=False)
        return round(float(m.box.map50), 4), round(float(m.box.map), 4)
    except Exception:
        return None, None


def benchmark_variant(
    variant_name: str,
    model_path: Path,
    precision: str,
    imgsz: int,
    device: str,
    frames: List[np.ndarray],
    camera: CameraCalibration,
    objects: ObjectsCatalog,
    warmup: int = 20,
    timed_frames: int = 100,
    repeats: int = 3,
    threads: int = 4,
    data_yaml: Optional[str] = None,
) -> dict:
    """Benchmark model-only latency/FPS and end-to-end processing FPS under controlled settings."""
    if device == "cpu":
        torch.set_num_threads(threads)

    detector = DetectorBackend(model_path, conf=0.25, iou=0.45, imgsz=imgsz, device=device)
    pipeline = PerceptionPipeline(detector=detector, camera=camera, objects=objects)

    # Preload fixed stream of `timed_frames` in RAM (excluding disk I/O)
    seq = [frames[i % len(frames)] for i in range(timed_frames)]

    # Warmup
    for i in range(warmup):
        detector.predict(frames[i % len(frames)])
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()

    model_latencies_ms: List[float] = []
    e2e_latencies_ms: List[float] = []

    for _ in range(repeats):
        for frm in seq:
            if device != "cpu" and torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            detector.predict(frm)
            if device != "cpu" and torch.cuda.is_available():
                torch.cuda.synchronize()
            model_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        for frm in seq:
            if device != "cpu" and torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pipeline.process_frame(frm)
            if device != "cpu" and torch.cuda.is_available():
                torch.cuda.synchronize()
            e2e_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(model_latencies_ms))
    p50_ms = float(np.percentile(model_latencies_ms, 50))
    p95_ms = float(np.percentile(model_latencies_ms, 95))
    fps = 1000.0 / max(1e-6, mean_ms)
    e2e_fps = 1000.0 / max(1e-6, float(np.mean(e2e_latencies_ms)))
    model_mb = round(model_path.stat().st_size / (1024 * 1024), 3)

    map50, map50_95 = _eval_map(model_path, data_yaml, imgsz, device)
    ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)

    return {
        "variant": variant_name,
        "device": "cuda" if device != "cpu" else "cpu",
        "hardware": f"{_hardware_label(device)} | {ram_gb}GB RAM | {platform.system()}",
        "backend": detector.backend,
        "provider": detector.active_provider,
        "precision": precision,
        "imgsz": imgsz,
        "batch": 1,
        "threads": threads if device == "cpu" else 0,
        "frames": timed_frames,
        "warmup": warmup,
        "repeat": repeats,
        "model_mb": model_mb,
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(p50_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "fps": round(fps, 2),
        "e2e_fps": round(e2e_fps, 2),
        "map50": map50 if map50 is not None else "N/A",
        "map50_95": map50_95 if map50_95 is not None else "N/A",
        "notes": "",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark model variants across CPU and GPU.")
    parser.add_argument("--images-dir", required=True, help="Representative test images directory")
    parser.add_argument("--data", default=None, help="Optional dataset.yaml to evaluate locked test mAP")
    parser.add_argument("--camera", default="configs/camera.example.yaml")
    parser.add_argument("--objects", default="configs/objects.yaml")
    parser.add_argument("--weights-pt", default="weights/best.pt")
    parser.add_argument("--onnx-fp32", default="weights/best_fp32_640.onnx")
    parser.add_argument("--onnx-int8", default="weights/best_int8_static_640.onnx")
    parser.add_argument("--onnx-small", default="weights/best_fp32_416.onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--small-imgsz", type=int, default=416)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args()

    imgs: List[np.ndarray] = []
    for p in sorted(Path(args.images_dir).iterdir()):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            im = cv2.imread(str(p))
            if im is not None:
                imgs.append(im)
        if len(imgs) >= 100:
            break
    if not imgs:
        raise ValueError(f"No readable images found in {args.images_dir}")

    cam = CameraCalibration.from_yaml(args.camera)
    objs = ObjectsCatalog.from_yaml(args.objects)

    specs = [
        ("PyTorch FP32 Baseline", Path(args.weights_pt), "FP32", args.imgsz),
        ("ONNX FP32", Path(args.onnx_fp32), "FP32", args.imgsz),
        ("ONNX Static INT8 PTQ", Path(args.onnx_int8), "INT8", args.imgsz),
        (f"ONNX FP32 ({args.small_imgsz})", Path(args.onnx_small), "FP32", args.small_imgsz),
    ]

    devices = ["cpu"] + (["0"] if torch.cuda.is_available() else [])
    rows: List[dict] = []

    for dev in devices:
        for vname, mpath, prec, sz in specs:
            if not mpath.exists():
                continue
            try:
                row = benchmark_variant(
                    variant_name=vname,
                    model_path=mpath,
                    precision=prec,
                    imgsz=sz,
                    device=dev,
                    frames=imgs,
                    camera=cam,
                    objects=objs,
                    warmup=args.warmup,
                    timed_frames=args.frames,
                    repeats=args.repeats,
                    threads=args.threads,
                    data_yaml=args.data,
                )
                rows.append(row)
            except Exception as exc:
                rows.append(
                    {
                        "variant": vname,
                        "device": "cuda" if dev != "cpu" else "cpu",
                        "hardware": _hardware_label(dev),
                        "backend": mpath.suffix.lstrip("."),
                        "provider": "N/A",
                        "precision": prec,
                        "imgsz": sz,
                        "batch": 1,
                        "threads": args.threads if dev == "cpu" else 0,
                        "frames": args.frames,
                        "warmup": args.warmup,
                        "repeat": args.repeats,
                        "model_mb": round(mpath.stat().st_size / (1024 * 1024), 3),
                        "mean_ms": "N/A",
                        "p50_ms": "N/A",
                        "p95_ms": "N/A",
                        "fps": "N/A",
                        "e2e_fps": "N/A",
                        "map50": "N/A",
                        "map50_95": "N/A",
                        "notes": f"Unsupported/failed: {exc}",
                    }
                )

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    valid_rows = [r for r in rows if isinstance(r["fps"], (int, float))]
    if valid_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
        labels = [f"{r['variant']}\n({r['device']})" for r in valid_rows]
        ax1.bar(labels, [r["fps"] for r in valid_rows], color="#2b6cb0")
        ax1.set_title("Model Inference FPS (higher is better)")
        ax1.tick_params(axis="x", rotation=25, labelsize=8.5)
        ax2.bar(labels, [r["model_mb"] for r in valid_rows], color="#2f855a")
        ax2.set_title("Artifact Size (MB, lower is better)")
        ax2.tick_params(axis="x", rotation=25, labelsize=8.5)
        fig.tight_layout()
        fig.savefig(str(reports_dir / "benchmark_comparison.png"), dpi=150)
        plt.close(fig)

    print(f"Saved benchmark results -> {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
