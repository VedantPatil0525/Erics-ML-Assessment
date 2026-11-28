"""Unified inference wrapper supporting PyTorch (.pt) and ONNX Runtime (.onnx) detectors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

from src.config import ID_TO_CLASS


@dataclass
class Detection:
    """Standardized 2D object detection record."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]

    def to_dict(self) -> dict:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox_xyxy": list(self.bbox_xyxy),
        }


def _nms_xyxy(
    boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45
) -> List[int]:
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


class UnifiedDetector:
    """Runs inference seamlessly on either a `.pt` Ultralytics checkpoint or an `.onnx` graph."""

    def __init__(
        self,
        model_path: str | Path,
        conf_threshold: float = 0.30,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: str = "cpu",
        class_names: Optional[Dict[int, str]] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.device = device
        self.class_names = class_names or dict(ID_TO_CLASS)
        self.backend = "onnx" if self.model_path.suffix.lower() == ".onnx" else "pt"

        if self.backend == "pt":
            self._yolo = YOLO(str(self.model_path))
            self._ort_session = None
            self._input_name = None
        else:
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if device != "cpu"
                else ["CPUExecutionProvider"]
            )
            self._ort_session = ort.InferenceSession(str(self.model_path), providers=providers)
            self._input_name = self._ort_session.get_inputs()[0].name
            self._yolo = None

    def _preprocess_letterbox(
        self, image_bgr: np.ndarray
    ) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        """Resize with aspect ratio preservation (letterbox) for YOLO ONNX input."""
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
        return np.ascontiguousarray(tensor), scale, (left, top)

    def predict(self, image_bgr: np.ndarray) -> List[Detection]:
        """Run object detection on a BGR image and return Detection objects."""
        if self.backend == "pt":
            res = self._yolo.predict(
                source=image_bgr,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )[0]
            detections: List[Detection] = []
            if res.boxes is None:
                return detections
            for box in res.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                cls_name = self.class_names.get(cls_id, str(cls_id))
                detections.append(
                    Detection(
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=conf,
                        bbox_xyxy=(x1, y1, x2, y2),
                    )
                )
            return detections

        # ONNX Runtime inference path (supports YOLOv8/YOLO11 [1, 4+C, N] output)
        blob, scale, (pad_x, pad_y) = self._preprocess_letterbox(image_bgr)
        raw_out = self._ort_session.run(None, {self._input_name: blob})[0]
        preds = np.squeeze(raw_out, axis=0)
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T  # [N, 4 + num_classes]

        boxes_xywh = preds[:, :4]
        cls_scores = preds[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(cls_ids)), cls_ids]

        mask = confs >= self.conf_threshold
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        cls_ids = cls_ids[mask]
        confs = confs[mask]

        # Convert letterbox xywh -> original image xyxy
        x1 = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0 - pad_x) / scale
        y1 = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0 - pad_y) / scale
        x2 = (boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0 - pad_x) / scale
        y2 = (boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0 - pad_y) / scale

        h, w = image_bgr.shape[:2]
        boxes_xyxy = np.stack(
            [
                np.clip(x1, 0, w),
                np.clip(y1, 0, h),
                np.clip(x2, 0, w),
                np.clip(y2, 0, h),
            ],
            axis=1,
        )

        # Class-wise NMS
        final_dets: List[Detection] = []
        for cid in np.unique(cls_ids):
            c_mask = cls_ids == cid
            c_boxes = boxes_xyxy[c_mask]
            c_confs = confs[c_mask]
            keep = _nms_xyxy(c_boxes, c_confs, self.iou_threshold)
            for idx in keep:
                b = c_boxes[idx]
                final_dets.append(
                    Detection(
                        class_id=int(cid),
                        class_name=self.class_names.get(int(cid), str(int(cid))),
                        confidence=float(c_confs[idx]),
                        bbox_xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                    )
                )
        return final_dets
