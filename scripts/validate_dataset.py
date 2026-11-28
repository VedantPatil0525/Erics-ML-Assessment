"""Automated dataset validation & Gate A integrity checker."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Set

import cv2
import numpy as np

from robotvision import CLASS_NAMES


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def validate_yolo_dataset(dataset_root: str | Path) -> Dict[str, object]:
    """Validate image readability, label format, coordinates, leakage, and split coverage."""
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    errors = []
    split_hashes: Dict[str, Set[str]] = {}
    split_stats: Dict[str, dict] = {}

    for split in ("train", "val", "test"):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        if not img_dir.exists() or not lbl_dir.exists():
            errors.append(f"Missing split directory: {split}")
            continue

        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        hashes: Set[str] = set()
        cls_counts = Counter()
        negatives = 0

        for img_p in imgs:
            im = cv2.imread(str(img_p))
            if im is None or im.size == 0:
                errors.append(f"Corrupt/unreadable image: {img_p}")
                continue
            hashes.add(_md5(img_p))

            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                errors.append(f"Missing label file for {img_p.name}")
                continue
            raw_lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not raw_lines:
                negatives += 1
                continue
            for ln in raw_lines:
                parts = ln.split()
                if len(parts) != 5:
                    errors.append(f"Malformed YOLO line in {lbl_p}: {ln}")
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = [float(v) for v in parts[1:]]
                if cid not in range(len(CLASS_NAMES)):
                    errors.append(f"Invalid class ID {cid} in {lbl_p}")
                    continue
                if not all(np.isfinite(v) for v in (xc, yc, bw, bh)):
                    errors.append(f"Non-finite coordinates in {lbl_p}")
                    continue
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    errors.append(f"Out-of-bounds or zero-area box in {lbl_p}: {ln}")
                    continue
                cls_counts[CLASS_NAMES[cid]] += 1

        split_hashes[split] = hashes
        split_stats[split] = {
            "images": len(imgs),
            "negatives": negatives,
            "class_counts": dict(cls_counts),
        }

    # Check exact cross-split image hash leakage
    splits = list(split_hashes.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            overlap = split_hashes[s1] & split_hashes[s2]
            if overlap:
                errors.append(f"Data leakage: {len(overlap)} identical images shared between {s1} and {s2}")

    # Gate A check: all 3 classes represented across train, val, test
    for sp, st in split_stats.items():
        for cname in CLASS_NAMES:
            if st["class_counts"].get(cname, 0) == 0:
                errors.append(f"Class '{cname}' has 0 instances in '{sp}' split.")

    return {"valid": len(errors) == 0, "errors": errors, "splits": split_stats}


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate unified YOLO dataset (Gate A).")
    parser.add_argument("--data-dir", required=True, help="Root directory containing images/ and labels/")
    args = parser.parse_args()

    report = validate_yolo_dataset(args.data_dir)
    print(json.dumps(report, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
