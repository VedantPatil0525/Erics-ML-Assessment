"""CPU and GPU FPS / latency / accuracy before-vs-after benchmarking."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch

from src.detection.predictor import UnifiedDetector


@dataclass
class VariantMetrics:
    """Measured latency, throughput (FPS), size, and detection count for one model variant."""

    variant_name: str
    model_path: str
    device: str
    size_mb: float
    mean_latency_ms: float
    fps: float
    avg_detections_per_frame: float


@dataclass
class BenchmarkReport:
    """Structured before-vs-after comparison across hardware targets."""

    cuda_available: bool
    gpu_name: Optional[str]
    num_frames_timed: int
    variants: List[VariantMetrics]

    def to_markdown_table(self) -> str:
        lines = [
            "| Variant | Device | Size (MB) | Latency (ms) | FPS | Avg Detections |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for v in self.variants:
            lines.append(
                f"| {v.variant_name} | {v.device} | {v.size_mb:.2f} | "
                f"{v.mean_latency_ms:.2f} | {v.fps:.2f} | {v.avg_detections_per_frame:.2f} |"
            )
        return "\n".join(lines)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def _time_detector(
    variant_name: str,
    model_path: Path,
    images: List[np.ndarray],
    device: str,
    imgsz: int,
    warmup: int = 3,
    repeats: int = 1,
) -> VariantMetrics:
    """Run warmup + timed inference loop on a list of images."""
    detector = UnifiedDetector(model_path=model_path, device=device, imgsz=imgsz)

    for img in images[:warmup]:
        detector.predict(img)

    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()

    det_counts: List[int] = []
    t0 = time.perf_counter()
    for _ in range(repeats):
        for img in images:
            dets = detector.predict(img)
            det_counts.append(len(dets))
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    total_frames = len(images) * repeats
    mean_ms = (elapsed / max(1, total_frames)) * 1000.0
    fps = total_frames / max(1e-9, elapsed)
    size_mb = model_path.stat().st_size / (1024 * 1024)

    return VariantMetrics(
        variant_name=variant_name,
        model_path=str(model_path),
        device=device,
        size_mb=round(size_mb, 3),
        mean_latency_ms=round(mean_ms, 2),
        fps=round(fps, 2),
        avg_detections_per_frame=round(sum(det_counts) / max(1, len(det_counts)), 2),
    )


def benchmark_detector_variants(
    variant_paths: Dict[str, Path],
    image_paths: List[Path],
    imgsz: int = 640,
    max_images: int = 15,
    repeats: int = 2,
) -> BenchmarkReport:
    """Benchmark multiple model variants on CPU and (when available) GPU."""
    loaded_images: List[np.ndarray] = []
    for p in image_paths[:max_images]:
        im = cv2.imread(str(p))
        if im is not None:
            loaded_images.append(im)
    if not loaded_images:
        raise ValueError("No valid images found for benchmarking.")

    devices = ["cpu"]
    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    if cuda_ok:
        devices.append("0")

    results: List[VariantMetrics] = []
    for dev in devices:
        dev_label = "cuda" if dev != "cpu" else "cpu"
        for name, path in variant_paths.items():
            if not path or not Path(path).exists():
                continue
            try:
                metrics = _time_detector(
                    variant_name=name,
                    model_path=Path(path),
                    images=loaded_images,
                    device=dev,
                    imgsz=imgsz,
                    repeats=repeats,
                )
                metrics.device = dev_label
                results.append(metrics)
            except Exception as exc:
                print(f"[Benchmark] Skipping {name} on {dev_label}: {exc}")

    return BenchmarkReport(
        cuda_available=cuda_ok,
        gpu_name=gpu_name,
        num_frames_timed=len(loaded_images) * repeats,
        variants=results,
    )
