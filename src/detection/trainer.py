"""Transfer learning training for navigation obstacle detection.

Supports:
- Ultralytics YOLO11n / YOLOv8n / YOLOv8s (fast, edge-ready transfer learning)
- Lightweight backbone swap comparison (e.g. `yolo11n.pt` vs `yolov8s.pt`)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch
from ultralytics import YOLO


@dataclass
class TrainingResult:
    """Summary of a completed transfer-learning run."""

    model_name: str
    best_weights_path: Path
    metrics: Dict[str, float]
    device: str


def resolve_device(preferred: Optional[str] = None) -> str:
    """Select CUDA GPU if available unless an explicit device is requested."""
    if preferred:
        return preferred
    return "0" if torch.cuda.is_available() else "cpu"


def train_detector(
    data_yaml: str | Path,
    model_weights: str = "yolo11n.pt",
    epochs: int = 15,
    imgsz: int = 640,
    batch: int = 16,
    project: str | Path = "runs/detect",
    name: str = "nav_detector",
    freeze: int = 10,
    device: Optional[str] = None,
    workers: int = 2,
) -> TrainingResult:
    """Fine-tune a pretrained YOLO model via transfer learning on target classes.

    Args:
        data_yaml: Path to YOLO dataset YAML file (`cone`, `barrier`, `stop_sign`).
        model_weights: Pretrained checkpoint (e.g., `yolo11n.pt`, `yolov8n.pt`, `yolov8s.pt`).
        epochs: Number of fine-tuning epochs.
        imgsz: Square training input resolution.
        batch: Batch size.
        project: Output directory root for training artifacts.
        name: Run sub-directory name.
        freeze: Number of initial backbone layers to freeze during transfer learning.
        device: `'0'` for GPU, `'cpu'` for CPU, or None for auto-detection.
        workers: DataLoader worker processes.
    """
    selected_device = resolve_device(device)
    model = YOLO(model_weights)

    train_results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(project),
        name=name,
        freeze=freeze,
        device=selected_device,
        workers=workers,
        exist_ok=True,
        verbose=True,
    )

    save_dir = Path(getattr(train_results, "save_dir", Path(project) / name))
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = save_dir / "weights" / "last.pt"

    val_model = YOLO(str(best_pt))
    val_metrics = val_model.val(data=str(data_yaml), imgsz=imgsz, device=selected_device, verbose=False)

    box_metrics = getattr(val_metrics, "box", None)
    metrics_dict = {
        "map50": float(getattr(box_metrics, "map50", 0.0)),
        "map50_95": float(getattr(box_metrics, "map", 0.0)),
        "precision": float(getattr(box_metrics, "mp", 0.0)),
        "recall": float(getattr(box_metrics, "mr", 0.0)),
    }

    return TrainingResult(
        model_name=model_weights,
        best_weights_path=best_pt,
        metrics=metrics_dict,
        device="cuda" if selected_device != "cpu" else "cpu",
    )
