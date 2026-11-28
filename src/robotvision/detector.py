"""Unified detector backend supporting PyTorch (.pt) and ONNX Runtime (.onnx)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

from robotvision import ID_TO_CLASS
from robotvision.geometry import DetectionRecord


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> List[int]:
    """Pure-NumPy Non-Maximum Suppression on [x1, y1, x2, y2] boxes."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter
        ious = np.where(union > 0, inter / union, 0.0)
        order = order[1:][ious <= iou_thresh]
    return keep


class DetectorBackend:
    """Adapter for PyTorch (.pt) and ONNX Runtime (.onnx) YOLO11/YOLOv8 models."""

    def __init__(
        self,
        weights_path: str | Path,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        device: str = "cpu",
        class_names: Optional[Dict[int, str]] = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Model weights not found: {self.weights_path}")
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.requested_device = str(device)
        self.class_names = class_names or dict(ID_TO_CLASS)
        self.backend = "onnx" if self.weights_path.suffix.lower() == ".onnx" else "pt"

        if self.backend == "pt":
            if self.requested_device not in {"cpu", "CPU"} and not torch.cuda.is_available():
                raise RuntimeError(
                    f"Requested GPU device '{self.requested_device}' but CUDA is unavailable."
                )
            self._yolo = YOLO(str(self.weights_path))
            self._ort_session = None
            self.active_provider = "PyTorch-CUDA" if self.requested_device != "cpu" else "PyTorch-CPU"
        else:
            avail = ort.get_available_providers()
            if self.requested_device not in {"cpu", "CPU"}:
                if "CUDAExecutionProvider" not in avail:
                    raise RuntimeError(
                        f"Requested GPU ONNX execution, but CUDAExecutionProvider is unavailable (available: {avail})."
                    )
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]

            self._ort_session = ort.InferenceSession(str(self.weights_path), providers=providers)
            active = self._ort_session.get_providers()
            if self.requested_device not in {"cpu", "CPU"} and "CUDAExecutionProvider" not in active:
                raise RuntimeError(
                    f"ONNX Runtime silently fell back to {active} instead of CUDAExecutionProvider."
                )
            self.active_provider = active[0]
            self._input_name = self._ort_session.get_inputs()[0].name
            self._yolo = None

    def _preprocess_letterbox(
        self, image_bgr: np.ndarray
    ) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        h, w = image_bgr.shape[:2]
        scale = min(self.imgsz / w, self.imgsz / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)

        pad_w = (self.imgsz - nw) / 2.0
        pad_h = (self.imgsz - nh) / 2.0
        top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
        left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))

        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]
        return np.ascontiguousarray(tensor), scale, (float(left), float(top))

    def predict(self, image_bgr: np.ndarray) -> List[DetectionRecord]:
        """Run inference and return DetectionRecord list in original-image pixel coordinates."""
        if image_bgr is None or image_bgr.size == 0:
            return []

        if self.backend == "pt":
            with torch.inference_mode():
                res = self._yolo.predict(
                    source=image_bgr,
                    conf=self.conf,
                    iou=self.iou,
                    imgsz=self.imgsz,
                    device=self.requested_device,
                    verbose=False,
                )[0]
            records: List[DetectionRecord] = []
            if res.boxes is None:
                return records
            for box in res.boxes:
                cid = int(box.cls[0].item())
                cname = self.class_names.get(cid, str(cid))
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                records.append(
                    DetectionRecord(
                        class_id=cid,
                        class_name=cname,
                        display_name=cname.replace("_", " ").title(),
                        confidence=float(box.conf[0].item()),
                        bbox_xyxy=(x1, y1, x2, y2),
                    )
                )
            return records

        blob, scale, (pad_x, pad_y) = self._preprocess_letterbox(image_bgr)
        raw_out = self._ort_session.run(None, {self._input_name: blob})[0]
        preds = np.squeeze(raw_out, axis=0)
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        boxes_xywh = preds[:, :4]
        cls_scores = preds[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(cls_ids)), cls_ids]

        mask = confs >= self.conf
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        cls_ids = cls_ids[mask]
        confs = confs[mask]

        x1 = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0 - pad_x) / scale
        y1 = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0 - pad_y) / scale
        x2 = (boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0 - pad_x) / scale
        y2 = (boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0 - pad_y) / scale

        h, w = image_bgr.shape[:2]
        boxes_xyxy = np.stack(
            [np.clip(x1, 0, w), np.clip(y1, 0, h), np.clip(x2, 0, w), np.clip(y2, 0, h)],
            axis=1,
        )

        final_records: List[DetectionRecord] = []
        for cid in np.unique(cls_ids):
            c_mask = cls_ids == cid
            c_boxes = boxes_xyxy[c_mask]
            c_confs = confs[c_mask]
            for idx in _nms_xyxy(c_boxes, c_confs, self.iou):
                b = c_boxes[idx]
                cname = self.class_names.get(int(cid), str(int(cid)))
                final_records.append(
                    DetectionRecord(
                        class_id=int(cid),
                        class_name=cname,
                        display_name=cname.replace("_", " ").title(),
                        confidence=float(c_confs[idx]),
                        bbox_xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                    )
                )
        return final_records
