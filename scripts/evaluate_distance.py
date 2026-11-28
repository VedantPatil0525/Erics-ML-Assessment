"""Evaluate geometric distance estimation against measured ground truth (Gate C)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

from robotvision.config import CameraCalibration, ObjectsCatalog
from robotvision.detector import DetectorBackend
from robotvision.geometry import DetectionRecord, estimate_distance


def _iou(b1: Tuple[float, float, float, float], b2: List[float]) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate distance estimation against ground truth.")
    parser.add_argument("--gt-json", required=True, help="JSON mapping filename -> list of GT {class_name, bbox_xyxy, true_distance_m}")
    parser.add_argument("--images-dir", required=True, help="Directory of test/measured images")
    parser.add_argument("--weights", default=None, help="Optional detector weights; if omitted, uses GT boxes to isolate geometry error")
    parser.add_argument("--camera", default="configs/camera.example.yaml")
    parser.add_argument("--objects", default="configs/objects.yaml")
    parser.add_argument("--method", default="pinhole_height", choices=["pinhole_height", "ground_plane"])
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--source-label", default="measured_validation", help="Label e.g. 'real_measured' or 'synthetic_geometry_check'")
    args = parser.parse_args()

    cam = CameraCalibration.from_yaml(args.camera)
    objs = ObjectsCatalog.from_yaml(args.objects)
    gt_data: Dict[str, List[dict]] = json.loads(Path(args.gt_json).read_text(encoding="utf-8"))
    detector = DetectorBackend(args.weights) if args.weights else None

    rows = []
    matched = 0
    misses = 0
    invalids = 0

    for fname, gt_list in gt_data.items():
        img_p = Path(args.images_dir) / fname
        img = cv2.imread(str(img_p))
        if img is None:
            continue

        if detector:
            preds = detector.predict(img)
        else:
            preds = [
                DetectionRecord(
                    class_id=0,
                    class_name=g["class_name"],
                    display_name=g["class_name"],
                    confidence=1.0,
                    bbox_xyxy=tuple(g["bbox_xyxy"]),
                )
                for g in gt_list
            ]

        for p in preds:
            estimate_distance(p, cam, objs, img.shape[:2], method=args.method)

        used = set()
        for gt in gt_list:
            best_i = -1
            best_iou = 0.0
            for idx, p in enumerate(preds):
                if idx in used or p.class_name != gt["class_name"]:
                    continue
                iou = _iou(p.bbox_xyxy, gt["bbox_xyxy"])
                if iou > best_iou:
                    best_iou = iou
                    best_i = idx
            if best_i < 0 or best_iou < 0.3:
                misses += 1
                continue
            used.add(best_i)
            p = preds[best_i]
            if not p.valid or p.distance_m is None:
                invalids += 1
                continue
            matched += 1
            true_d = float(gt["true_distance_m"])
            err = p.distance_m - true_d
            abs_err = abs(err)
            rel_err = (abs_err / true_d * 100.0) if true_d > 0 else float("nan")
            rows.append(
                {
                    "source_type": args.source_label,
                    "filename": fname,
                    "class": gt["class_name"],
                    "true_m": round(true_d, 3),
                    "pred_m": round(p.distance_m, 3),
                    "error_m": round(err, 3),
                    "abs_error_m": round(abs_err, 3),
                    "rel_error_pct": round(rel_err, 2),
                }
            )

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "distance_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["source_type", "filename", "class", "true_m", "pred_m", "error_m", "abs_error_m", "rel_error_pct"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if rows:
        abs_errs = [r["abs_error_m"] for r in rows]
        sq_errs = [r["error_m"] ** 2 for r in rows]
        rel_errs = [r["rel_error_pct"] for r in rows if math.isfinite(r["rel_error_pct"])]
        summary = {
            "source_type": args.source_label,
            "matched": matched,
            "misses": misses,
            "invalids": invalids,
            "mae_m": round(float(np.mean(abs_errs)), 4),
            "rmse_m": round(float(np.sqrt(np.mean(sq_errs))), 4),
            "median_ae_m": round(float(np.median(abs_errs)), 4),
            "mape_pct": round(float(np.mean(rel_errs)), 2) if rel_errs else None,
        }
        # Plot predicted vs true and error vs distance
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        trues = [r["true_m"] for r in rows]
        preds_v = [r["pred_m"] for r in rows]
        ax1.scatter(trues, preds_v, alpha=0.7)
        lim = max(max(trues), max(preds_v)) * 1.05
        ax1.plot([0, lim], [0, lim], "r--", label="Ideal")
        ax1.set_xlabel("True Distance (m)")
        ax1.set_ylabel("Predicted Distance (m)")
        ax1.set_title(f"Predicted vs True ({args.source_label})")
        ax1.legend()

        ax2.scatter(trues, [r["error_m"] for r in rows], alpha=0.7, color="orange")
        ax2.axhline(0.0, color="k", linestyle="--")
        ax2.set_xlabel("True Distance (m)")
        ax2.set_ylabel("Signed Error (m)")
        ax2.set_title("Distance Error vs Range")
        fig.tight_layout()
        fig.savefig(str(reports_dir / "distance_validation.png"), dpi=150)
        plt.close(fig)
    else:
        summary = {"source_type": args.source_label, "matched": 0, "misses": misses, "invalids": invalids}

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
