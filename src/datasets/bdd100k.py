"""BDD100K dataset parser and YOLO format converter.

Note on BDD100K class taxonomy:
- Standard BDD100K 10-class 2D detection labels contain:
  pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light, traffic sign.
  Notice that `traffic sign` groups all road signs together (including stop signs), while
  `traffic cone` and `barrier` are NOT in the 10-class 2D bounding-box task.
- BDD100K 40-class semantic/instance segmentation labels DO include `traffic cone` and
  barrier-like classes (`guard rail`, `fence`, `wall`).
This module supports converting both BDD100K 2D detection JSONs and 40-class segmentation
masks into unified YOLO bounding-box labels for (`cone`, `barrier`, `stop_sign`), and
combining them with supplementary datasets (Open Images / Roboflow / synthetic).
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from src.config import CLASS_TO_ID

# BDD100K 10-class 2D detection category names
BDD100K_DET_CLASSES = (
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic sign",
)

# Default BDD100K 40-class trainId mapping subset relevant to robotics obstacles
# (BDD100K drivable/sem_seg trainIds follow Cityscapes-compatible + BDD extensions)
DEFAULT_SEG_CLASS_MAP: Dict[int, str] = {
    20: "stop_sign",  # traffic sign
    29: "barrier",    # guard rail / roadside barrier (BDD extension / fence=13)
    13: "barrier",    # fence / barrier
    33: "cone",       # traffic cone (if present in extended BDD100K masks)
}


@dataclass
class BDD100KStats:
    """Summary statistics from converting a BDD100K split."""

    images_processed: int = 0
    images_with_targets: int = 0
    boxes_written: int = 0
    class_counts: Dict[str, int] = field(
        default_factory=lambda: {"cone": 0, "barrier": 0, "stop_sign": 0}
    )


class BDD100KConverter:
    """Convert BDD100K 2D JSON labels and/or segmentation masks to YOLO format."""

    def __init__(
        self,
        det_label_map: Optional[Dict[str, str]] = None,
        seg_id_map: Optional[Dict[int, str]] = None,
        min_box_px: int = 12,
        include_generic_traffic_sign_as_stop_sign: bool = False,
    ) -> None:
        """Initialize converter.

        Args:
            det_label_map: Optional override mapping BDD100K JSON category names to target
                class names (`cone`, `barrier`, `stop_sign`).
            seg_id_map: Optional override mapping segmentation pixel IDs to target classes.
            min_box_px: Minimum bounding-box side length in pixels to retain.
            include_generic_traffic_sign_as_stop_sign: If True, maps BDD100K's generic
                `traffic sign` detection box to `stop_sign` (useful when treating BDD100K
                traffic signs as sign proposals prior to fine-grained filtering).
        """
        self.det_label_map: Dict[str, str] = dict(det_label_map or {})
        if include_generic_traffic_sign_as_stop_sign and "traffic sign" not in self.det_label_map:
            self.det_label_map["traffic sign"] = "stop_sign"
        # Explicit aliases if a custom/extended BDD100K JSON has finer labels
        self.det_label_map.setdefault("traffic cone", "cone")
        self.det_label_map.setdefault("cone", "cone")
        self.det_label_map.setdefault("barrier", "barrier")
        self.det_label_map.setdefault("guard rail", "barrier")
        self.det_label_map.setdefault("stop sign", "stop_sign")

        self.seg_id_map: Dict[int, str] = dict(seg_id_map or DEFAULT_SEG_CLASS_MAP)
        self.min_box_px = min_box_px

    @staticmethod
    def _xyxy_to_yolo(
        x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int
    ) -> Tuple[float, float, float, float]:
        """Convert pixel xyxy box to normalized YOLO (xc, yc, w, h)."""
        x1 = max(0.0, min(float(img_w), x1))
        y1 = max(0.0, min(float(img_h), y1))
        x2 = max(0.0, min(float(img_w), x2))
        y2 = max(0.0, min(float(img_h), y2))
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        xc = (x1 + x2) / (2.0 * img_w)
        yc = (y1 + y2) / (2.0 * img_h)
        return xc, yc, bw / img_w, bh / img_h

    def extract_boxes_from_det_entry(
        self, entry: dict, img_w: int = 1280, img_h: int = 720
    ) -> List[Tuple[int, float, float, float, float]]:
        """Extract normalized YOLO boxes from a single BDD100K image JSON entry."""
        yolo_boxes: List[Tuple[int, float, float, float, float]] = []
        for lbl in entry.get("labels", []):
            cat = str(lbl.get("category", "")).strip().lower()
            attrs = lbl.get("attributes", {}) or {}
            # Check if a finer sign attribute is provided
            if cat == "traffic sign" and str(attrs.get("type", "")).lower() == "stop":
                target_cls = "stop_sign"
            else:
                target_cls = self.det_label_map.get(cat)

            if target_cls not in CLASS_TO_ID:
                continue

            box2d = lbl.get("box2d")
            if not box2d:
                continue
            x1, y1 = float(box2d["x1"]), float(box2d["y1"])
            x2, y2 = float(box2d["x2"]), float(box2d["y2"])
            if (x2 - x1) < self.min_box_px or (y2 - y1) < self.min_box_px:
                continue

            xc, yc, nw, nh = self._xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h)
            yolo_boxes.append((CLASS_TO_ID[target_cls], xc, yc, nw, nh))
        return yolo_boxes

    def extract_boxes_from_seg_mask(
        self, mask_path: str | Path
    ) -> List[Tuple[int, float, float, float, float]]:
        """Extract connected-component bounding boxes from a BDD100K segmentation mask."""
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            return []
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        img_h, img_w = mask.shape[:2]
        yolo_boxes: List[Tuple[int, float, float, float, float]] = []

        for seg_id, target_cls in self.seg_id_map.items():
            if target_cls not in CLASS_TO_ID:
                continue
            binary = (mask == seg_id).astype(np.uint8)
            if not np.any(binary):
                continue
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            for comp_id in range(1, num_labels):
                x, y, w, h, area = stats[comp_id]
                if w < self.min_box_px or h < self.min_box_px or area < self.min_box_px * 4:
                    continue
                xc, yc, nw, nh = self._xyxy_to_yolo(x, y, x + w, y + h, img_w, img_h)
                yolo_boxes.append((CLASS_TO_ID[target_cls], xc, yc, nw, nh))
        return yolo_boxes

    def convert_split(
        self,
        images_dir: str | Path,
        output_dir: str | Path,
        split_name: str = "train",
        det_json_path: Optional[str | Path] = None,
        seg_masks_dir: Optional[str | Path] = None,
        max_images: Optional[int] = None,
        keep_empty_images: bool = False,
        copy_images: bool = True,
    ) -> BDD100KStats:
        """Convert a BDD100K split (images + JSON and/or masks) into YOLO directory structure."""
        images_dir = Path(images_dir)
        out_img_dir = Path(output_dir) / "images" / split_name
        out_lbl_dir = Path(output_dir) / "labels" / split_name
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        stats = BDD100KStats()
        entries_by_name: Dict[str, dict] = {}
        if det_json_path and Path(det_json_path).exists():
            raw = json.loads(Path(det_json_path).read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    if "name" in item:
                        entries_by_name[item["name"]] = item

        image_files = sorted(
            p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if max_images is not None:
            image_files = image_files[:max_images]

        id_to_cls = {v: k for k, v in CLASS_TO_ID.items()}

        for img_path in image_files:
            stats.images_processed += 1
            boxes: List[Tuple[int, float, float, float, float]] = []

            if img_path.name in entries_by_name:
                boxes.extend(self.extract_boxes_from_det_entry(entries_by_name[img_path.name]))

            if seg_masks_dir:
                mask_candidate = Path(seg_masks_dir) / f"{img_path.stem}.png"
                if mask_candidate.exists():
                    boxes.extend(self.extract_boxes_from_seg_mask(mask_candidate))

            if not boxes and not keep_empty_images:
                continue

            if boxes:
                stats.images_with_targets += 1
            stats.boxes_written += len(boxes)
            for cls_id, *_ in boxes:
                stats.class_counts[id_to_cls[cls_id]] += 1

            lbl_path = out_lbl_dir / f"{img_path.stem}.txt"
            lines = [f"{cid} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}" for cid, xc, yc, nw, nh in boxes]
            lbl_path.write_text("\n".join(lines), encoding="utf-8")

            dst_img = out_img_dir / img_path.name
            if copy_images and not dst_img.exists():
                shutil.copy2(img_path, dst_img)

        return stats
