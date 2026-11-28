"""Edge optimization techniques: magnitude pruning, ONNX export, and INT8 quantization."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics import YOLO


@dataclass
class OptimizationArtifacts:
    """Paths and statistics produced during edge optimization."""

    baseline_pt: Path
    pruned_pt: Path
    onnx_fp32: Path
    onnx_int8_dynamic: Path
    onnx_int8_static: Optional[Path]
    sparsity_before: float
    sparsity_after_pruning: float
    sizes_mb: Dict[str, float]


def measure_sparsity(model: nn.Module) -> float:
    """Compute fraction of zero weights across all Conv2d and Linear layers."""
    total_params = 0
    zero_params = 0
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            w = module.weight.detach()
            total_params += w.numel()
            zero_params += int((w == 0).sum().item())
    return (zero_params / total_params) if total_params > 0 else 0.0


def apply_l1_pruning(
    weights_path: str | Path,
    output_path: str | Path,
    amount: float = 0.30,
) -> Tuple[Path, float, float]:
    """Apply L1 unstructured magnitude pruning to Conv2d layers and save permanent pruned checkpoint.

    Args:
        weights_path: Source `.pt` checkpoint.
        output_path: Destination `.pt` checkpoint path.
        amount: Fraction of weights to prune per Conv2d layer (e.g., 0.30 = 30%).
    """
    weights_path = Path(weights_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load full Ultralytics checkpoint dict and clone nn.Module
    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    was_half = (
        isinstance(ckpt, dict)
        and ckpt.get("model") is not None
        and next(ckpt["model"].parameters()).dtype == torch.float16
    )
    yolo = YOLO(str(weights_path))
    nn_model = copy.deepcopy(yolo.model).float()

    sparsity_before = measure_sparsity(nn_model)
    for module in nn_model.modules():
        if isinstance(module, nn.Conv2d):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")
    sparsity_after = measure_sparsity(nn_model)

    # Preserve Ultralytics checkpoint metadata and dtype while swapping pruned model weights
    if isinstance(ckpt, dict):
        ckpt["model"] = nn_model.half() if was_half else nn_model.float()
        torch.save(ckpt, str(output_path))
    else:
        torch.save(nn_model, str(output_path))

    return output_path, sparsity_before, sparsity_after


class _ImageCalibrationReader(CalibrationDataReader):
    """Calibration data reader for static ONNX INT8 quantization."""

    def __init__(self, image_paths: List[Path], input_name: str, imgsz: int = 640) -> None:
        self.input_name = input_name
        self.imgsz = imgsz
        self.samples: List[np.ndarray] = []
        for p in image_paths[:20]:
            img = cv2.imread(str(p))
            if img is None:
                continue
            h, w = img.shape[:2]
            scale = min(imgsz / w, imgsz / h)
            nw, nh = int(round(w * scale)), int(round(h * scale))
            resized = cv2.resize(img, (nw, nh))
            canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
            dx, dy = (imgsz - nw) // 2, (imgsz - nh) // 2
            canvas[dy : dy + nh, dx : dx + nw] = resized
            rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensor = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]
            self.samples.append(np.ascontiguousarray(tensor))
        self._iter = iter(self.samples)

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        try:
            return {self.input_name: next(self._iter)}
        except StopIteration:
            return None


def export_onnx_and_quantize(
    weights_path: str | Path,
    export_dir: str | Path,
    imgsz: int = 640,
    prune_amount: float = 0.30,
    calib_images: Optional[List[Path]] = None,
) -> OptimizationArtifacts:
    """Produce pruned `.pt`, FP32 `.onnx`, dynamic INT8 `.onnx`, and optional static INT8 `.onnx`."""
    weights_path = Path(weights_path)
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    # 1. Prune checkpoint
    pruned_pt = export_dir / f"{weights_path.stem}_pruned.pt"
    _, sparsity_before, sparsity_after = apply_l1_pruning(
        weights_path, pruned_pt, amount=prune_amount
    )

    # 2. Export baseline FP32 model to ONNX
    yolo = YOLO(str(weights_path))
    exported_path = Path(
        yolo.export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False)
    )
    onnx_fp32 = export_dir / f"{weights_path.stem}_fp32.onnx"
    if exported_path.resolve() != onnx_fp32.resolve():
        onnx_fp32.write_bytes(exported_path.read_bytes())

    # 3. Dynamic INT8 quantization (MatMul/Conv weight quantization, zero calibration needed)
    onnx_pre = export_dir / f"{weights_path.stem}_pre.onnx"
    try:
        quant_pre_process(str(onnx_fp32), str(onnx_pre))
        quant_source = onnx_pre
    except Exception:
        quant_source = onnx_fp32

    onnx_int8_dyn = export_dir / f"{weights_path.stem}_int8_dynamic.onnx"
    quantize_dynamic(
        model_input=str(quant_source),
        model_output=str(onnx_int8_dyn),
        weight_type=QuantType.QUInt8,
    )

    # 4. Optional Static INT8 QDQ quantization when calibration images are provided
    onnx_int8_static: Optional[Path] = None
    if calib_images:
        try:
            model_proto = onnx.load(str(quant_source))
            input_name = model_proto.graph.input[0].name
            reader = _ImageCalibrationReader(calib_images, input_name=input_name, imgsz=imgsz)
            candidate_static = export_dir / f"{weights_path.stem}_int8_static.onnx"
            quantize_static(
                model_input=str(quant_source),
                model_output=str(candidate_static),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
            )
            onnx_int8_static = candidate_static
        except Exception:
            onnx_int8_static = None

    if onnx_pre.exists():
        onnx_pre.unlink()

    def _mb(p: Optional[Path]) -> float:
        return round(p.stat().st_size / (1024 * 1024), 3) if p and p.exists() else 0.0

    sizes = {
        "baseline_pt_mb": _mb(weights_path),
        "pruned_pt_mb": _mb(pruned_pt),
        "onnx_fp32_mb": _mb(onnx_fp32),
        "onnx_int8_dynamic_mb": _mb(onnx_int8_dyn),
    }
    if onnx_int8_static:
        sizes["onnx_int8_static_mb"] = _mb(onnx_int8_static)

    return OptimizationArtifacts(
        baseline_pt=weights_path,
        pruned_pt=pruned_pt,
        onnx_fp32=onnx_fp32,
        onnx_int8_dynamic=onnx_int8_dyn,
        onnx_int8_static=onnx_int8_static,
        sparsity_before=sparsity_before,
        sparsity_after_pruning=sparsity_after,
        sizes_mb=sizes,
    )
