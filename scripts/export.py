"""Export fine-tuned YOLO11n to ONNX FP32, Static INT8 PTQ (train-calibrated), and reduced-res fallback."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from robotvision.detector import DetectorBackend
from ultralytics import YOLO


class _TrainCalibrationReader(CalibrationDataReader):
    """Calibration reader strictly consuming representative training images (never test/val)."""

    def __init__(self, train_images: List[Path], input_name: str, imgsz: int = 640) -> None:
        self.input_name = input_name
        self.samples: List[np.ndarray] = []
        for p in train_images:
            img = cv2.imread(str(p))
            if img is None:
                continue
            h, w = img.shape[:2]
            scale = min(imgsz / w, imgsz / h)
            nw, nh = int(round(w * scale)), int(round(h * scale))
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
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


def verify_quantized_onnx(onnx_path: Path) -> Dict[str, object]:
    """Inspect ONNX graph to verify quantized operators (QuantizeLinear/QLinearConv) exist."""
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    op_types = {node.op_type for node in model.graph.node}
    quant_ops = sorted(op for op in op_types if "Quantize" in op or "QLinear" in op or "Integer" in op)
    return {
        "valid_onnx": True,
        "quantized_ops": quant_ops,
        "is_quantized": len(quant_ops) > 0,
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
    }


def check_export_parity(pt_weights: Path, onnx_path: Path, sample_img_path: Path, imgsz: int) -> dict:
    """Compare PT baseline and exported ONNX outputs on a fixed image."""
    img = cv2.imread(str(sample_img_path))
    if img is None:
        return {"checked": False}
    pt_det = DetectorBackend(pt_weights, conf=0.25, iou=0.45, imgsz=imgsz, device="cpu")
    ox_det = DetectorBackend(onnx_path, conf=0.25, iou=0.45, imgsz=imgsz, device="cpu")
    p_pt = pt_det.predict(img)
    p_ox = ox_det.predict(img)
    return {
        "checked": True,
        "pt_count": len(p_pt),
        "onnx_count": len(p_ox),
        "pt_top_conf": round(max((d.confidence for d in p_pt), default=0.0), 4),
        "onnx_top_conf": round(max((d.confidence for d in p_ox), default=0.0), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export and optimize YOLO11n for edge deployment.")
    parser.add_argument("--weights", default="weights/best.pt", help="Trained PyTorch checkpoint")
    parser.add_argument("--train-images-dir", required=True, help="Strictly training images folder for PTQ calibration")
    parser.add_argument("--output-dir", default="weights", help="Output directory for exported artifacts")
    parser.add_argument("--imgsz", type=int, default=640, help="Primary input resolution")
    parser.add_argument("--fallback-imgsz", type=int, default=416, help="Reduced resolution ONNX fallback")
    parser.add_argument("--calib-count", type=int, default=150, help="Number of training images for static INT8 PTQ (100-300)")
    args = parser.parse_args()

    train_dir = Path(args.train_images_dir)
    if any(forbidden in train_dir.parts for forbidden in ("val", "test")):
        raise ValueError(f"Calibration directory MUST come from train split, not val/test: {train_dir}")

    weights_p = Path(args.weights)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_imgs = sorted(p for p in train_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not train_imgs:
        raise FileNotFoundError(f"No training images found in {train_dir}")
    calib_imgs = train_imgs[: args.calib_count]

    yolo = YOLO(str(weights_p))

    # 1. Export ONNX FP32 (batch=1, fixed imgsz)
    raw_onnx = Path(yolo.export(format="onnx", imgsz=args.imgsz, opset=17, dynamic=False, batch=1))
    onnx_fp32 = out_dir / f"{weights_p.stem}_fp32_{args.imgsz}.onnx"
    onnx_fp32.write_bytes(raw_onnx.read_bytes())
    onnx.checker.check_model(onnx.load(str(onnx_fp32)))

    # 2. Export reduced-resolution ONNX FP32 fallback
    raw_small = Path(yolo.export(format="onnx", imgsz=args.fallback_imgsz, opset=17, dynamic=False, batch=1))
    onnx_small = out_dir / f"{weights_p.stem}_fp32_{args.fallback_imgsz}.onnx"
    onnx_small.write_bytes(raw_small.read_bytes())
    onnx.checker.check_model(onnx.load(str(onnx_small)))

    # 3. Static INT8 PTQ ONNX using strictly training images
    onnx_pre = out_dir / f"{weights_p.stem}_pre.onnx"
    onnx_int8 = out_dir / f"{weights_p.stem}_int8_static_{args.imgsz}.onnx"
    int8_info: Dict[str, object] = {"attempted": True, "success": False}
    try:
        try:
            quant_pre_process(str(onnx_fp32), str(onnx_pre))
            quant_src = onnx_pre
        except Exception:
            quant_src = onnx_fp32

        proto = onnx.load(str(quant_src))
        in_name = proto.graph.input[0].name
        reader = _TrainCalibrationReader(calib_imgs, input_name=in_name, imgsz=args.imgsz)
        quantize_static(
            model_input=str(quant_src),
            model_output=str(onnx_int8),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )
        int8_info = verify_quantized_onnx(onnx_int8)
        int8_info["success"] = bool(int8_info.get("is_quantized", False))
    except Exception as exc:
        int8_info["error"] = str(exc)
    finally:
        if onnx_pre.exists():
            onnx_pre.unlink()

    parity = check_export_parity(weights_p, onnx_fp32, calib_imgs[0], args.imgsz)
    summary = {
        "baseline_pt": str(weights_p),
        "onnx_fp32": str(onnx_fp32),
        "onnx_reduced_res": str(onnx_small),
        "onnx_int8_static": str(onnx_int8) if int8_info.get("success") else None,
        "int8_verification": int8_info,
        "calibration_images_used": len(calib_imgs),
        "parity_fp32": parity,
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
