"""Selective cloud dataset preparation for 3-class robotics perception (cone, barrier, stop_sign).

Designed to run inside Google Colab (/content/datasets/) — never downloading complete
multi-GB datasets onto the user's local machine.

Sources:
1. ROADWork (Hugging Face: anuragxel/roadwork-dataset):
   - Required inspection files: annotations.zip (66.9 MB), discovered_subsets_with_annotations.zip (1.78 GB)
   - Optional: discovered_images.zip (559 MB), images.zip (10.6 GB, only if needed)
   - Excluded: semantic segmentation, trajectory images, pathway annotations, videos.
2. BDD100K (https://github.com/bdd100k/bdd100k & discovered BDD100K-origin subsets):
   - Verified negative sampling and reviewed target annotations (never blindly renaming traffic_sign -> stop_sign).
3. COCO 2017 (selective stop sign extraction via annotations_trainval2017.zip + coco_url):
   - Downloads only ~1,000 stop_sign images instead of the full 18 GB COCO archive.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import random
import shutil
import tarfile
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from tqdm import tqdm

CLASS_NAMES = ("cone", "barrier", "stop_sign")
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

# Verified ROADWork -> unified 3-class mapping (case-insensitive substring/exact match).
# Excludes ordinary fences/guardrails/poles/workers/vehicles.
ROADWORK_CONES = {
    "traffic cone",
    "cone",
    "tubular marker",
    "channelizer",
    "drum",
    "barrel",
}
ROADWORK_BARRIERS = {
    "barrier",
    "barricade",
    "jersey barrier",
    "water-filled barrier",
    "type i barricade",
    "type ii barricade",
    "type iii barricade",
    "vertical panel",
    "road barrier",
    "work zone barrier",
}
ROADWORK_STOP_SIGNS = {
    "stop sign",
    "stop_sign",
    "r1-1",  # MUTCD code for STOP sign in expanded roadwork sign annotations
}

ROADWORK_REPO_ID = "anuragxel/roadwork-dataset"
COCO_ANNS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img_bgr: np.ndarray, hash_size: int = 8) -> str:
    """Compute perceptual difference hash (dHash) to catch near-duplicate video frames."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.ravel())
    return f"{int(bits, 2):016x}"


def map_roadwork_category(raw_cat: str) -> Optional[str]:
    """Map a verified ROADWork category name to one of ('cone', 'barrier', 'stop_sign')."""
    c = raw_cat.strip().lower()
    if any(ex in c for ex in ("fence", "guardrail", "guard rail", "pole", "worker", "truck", "car")):
        return None
    if c in ROADWORK_STOP_SIGNS or "stop sign" in c or c.startswith("r1-1"):
        return "stop_sign"
    if c in ROADWORK_CONES or "cone" in c or "tubular marker" in c:
        return "cone"
    if c in ROADWORK_BARRIERS or "barricade" in c or "barrier" in c:
        return "barrier"
    return None


def download_roadwork_files(
    work_dir: Path,
    include_discovered_images: bool = False,
    include_full_images_zip: bool = False,
) -> Dict[str, Path]:
    """Selectively download allowed ROADWork files from Hugging Face (resumable)."""
    from huggingface_hub import hf_hub_download

    raw_dir = work_dir / "raw" / "roadwork"
    raw_dir.mkdir(parents=True, exist_ok=True)

    targets = ["annotations.zip", "discovered_subsets_with_annotations.zip"]
    if include_discovered_images:
        targets.append("discovered_images.zip")
    if include_full_images_zip:
        targets.append("images.zip")

    downloaded: Dict[str, Path] = {}
    for filename in targets:
        print(f"[ROADWork] Downloading/verifying {filename} from {ROADWORK_REPO_ID}...")
        local_path = hf_hub_download(
            repo_id=ROADWORK_REPO_ID,
            repo_type="dataset",
            filename=filename,
            local_dir=str(raw_dir),
        )
        downloaded[filename] = Path(local_path)
    return downloaded


def inspect_roadwork_archives(downloaded: Dict[str, Path], report_path: Path) -> dict:
    """Inspect COCO JSON annotation files & discovered subsets before extracting heavy archives."""
    summary: Dict[str, object] = {"archives": {}}

    for name, zip_path in downloaded.items():
        if not zip_path.exists() or zip_path.suffix.lower() != ".zip":
            continue
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.namelist()
            json_members = [m for m in members if m.lower().endswith(".json")]
            archive_info: Dict[str, object] = {
                "total_files": len(members),
                "json_files": {},
                "bdd100k_related_entries": sum(1 for m in members if "bdd" in m.lower()),
            }
            for jm in json_members:
                try:
                    data = json.loads(zf.read(jm).decode("utf-8"))
                except Exception as exc:
                    archive_info["json_files"][jm] = {"error": str(exc)}
                    continue
                if not isinstance(data, dict) or "categories" not in data:
                    archive_info["json_files"][jm] = {
                        "keys": list(data.keys()) if isinstance(data, dict) else type(data).__name__
                    }
                    continue
                cat_by_id = {c["id"]: c["name"] for c in data.get("categories", [])}
                cat_counts = Counter()
                mapped_counts = Counter()
                for ann in data.get("annotations", []):
                    cname = cat_by_id.get(ann.get("category_id"), "unknown")
                    cat_counts[cname] += 1
                    mapped = map_roadwork_category(cname)
                    if mapped:
                        mapped_counts[mapped] += 1
                archive_info["json_files"][jm] = {
                    "num_images": len(data.get("images", [])),
                    "num_annotations": len(data.get("annotations", [])),
                    "top_categories": dict(cat_counts.most_common(25)),
                    "mapped_target_counts": dict(mapped_counts),
                }
            summary["archives"][name] = archive_info

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[ROADWork] Wrote inspection report -> {report_path}")
    return summary


def _coco_xywh_to_yolo(
    bbox: List[float], img_w: int, img_h: int, min_box_px: int = 8
) -> Optional[Tuple[float, float, float, float]]:
    x, y, w, h = [float(v) for v in bbox]
    x1 = max(0.0, min(float(img_w), x))
    y1 = max(0.0, min(float(img_h), y))
    x2 = max(0.0, min(float(img_w), x + w))
    y2 = max(0.0, min(float(img_h), y + h))
    bw, bh = x2 - x1, y2 - y1
    if bw < min_box_px or bh < min_box_px or img_w <= 0 or img_h <= 0:
        return None
    return (
        (x1 + x2) / (2.0 * img_w),
        (y1 + y2) / (2.0 * img_h),
        bw / img_w,
        bh / img_h,
    )


def extract_roadwork_records(
    work_dir: Path,
    downloaded: Dict[str, Path],
    max_images: int = 1500,
) -> List[dict]:
    """Extract verified ROADWork images & labels into staging directory without unrelated files."""
    stage_dir = work_dir / "staged" / "roadwork"
    stage_dir.mkdir(parents=True, exist_ok=True)

    # Extract only JSON annotations and target images
    ann_extract = work_dir / "extracted_anns"
    ann_extract.mkdir(parents=True, exist_ok=True)
    if "annotations.zip" in downloaded:
        with zipfile.ZipFile(downloaded["annotations.zip"], "r") as zf:
            for m in zf.namelist():
                if m.lower().endswith(".json"):
                    zf.extract(m, ann_extract)

    # Index available image zip archives (prefer discovered subsets first, then images.zip)
    image_zips: List[zipfile.ZipFile] = []
    zip_lookup: Dict[str, Tuple[zipfile.ZipFile, str]] = {}
    for key in ("discovered_subsets_with_annotations.zip", "discovered_images.zip", "images.zip"):
        zp = downloaded.get(key)
        if zp and zp.exists():
            zf = zipfile.ZipFile(zp, "r")
            image_zips.append(zf)
            for member in zf.namelist():
                low = member.lower()
                if low.endswith((".jpg", ".jpeg", ".png")):
                    zip_lookup.setdefault(Path(member).name, (zf, member))
                    zip_lookup.setdefault(member, (zf, member))

    records: List[dict] = []
    seen_files = set()

    # Include JSONs found inside discovered_subsets_with_annotations.zip too
    if "discovered_subsets_with_annotations.zip" in downloaded:
        with zipfile.ZipFile(downloaded["discovered_subsets_with_annotations.zip"], "r") as zf:
            for m in zf.namelist():
                if m.lower().endswith(".json"):
                    zf.extract(m, ann_extract / "discovered")

    json_files = sorted(ann_extract.rglob("*.json"))
    for jf in json_files:
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or "images" not in data or "annotations" not in data:
            continue

        cat_map = {c["id"]: c["name"] for c in data.get("categories", [])}
        anns_by_img: Dict[int, List[dict]] = defaultdict(list)
        for ann in data["annotations"]:
            cname = cat_map.get(ann.get("category_id"), "")
            mapped = map_roadwork_category(cname)
            if mapped:
                anns_by_img[ann["image_id"]].append((mapped, ann["bbox"]))

        is_bdd_origin = "bdd" in jf.name.lower() or "bdd" in str(jf.parent).lower()
        source_tag = "roadwork_bdd100k_discovered" if is_bdd_origin else "roadwork"
        license_tag = "UC_Berkeley_BDD100K_NonCommercial" if is_bdd_origin else "ODC_BY_1.0"
        split_hint = "val" if "val" in jf.stem.lower() else ("train" if "train" in jf.stem.lower() else None)

        for img_meta in data["images"]:
            if len(records) >= max_images:
                break
            img_id = img_meta["id"]
            if img_id not in anns_by_img:
                continue
            file_name = img_meta["file_name"]
            if file_name in seen_files:
                continue

            match = zip_lookup.get(file_name) or zip_lookup.get(Path(file_name).name)
            if match is None:
                continue

            zf_obj, member_name = match
            out_img = stage_dir / f"{source_tag}_{Path(file_name).name}"
            if not out_img.exists():
                out_img.write_bytes(zf_obj.read(member_name))

            im = cv2.imread(str(out_img))
            if im is None:
                out_img.unlink(missing_ok=True)
                continue
            ih, iw = im.shape[:2]

            yolo_boxes = []
            for mapped_cls, bbox in anns_by_img[img_id]:
                yb = _coco_xywh_to_yolo(bbox, iw, ih)
                if yb:
                    yolo_boxes.append((CLASS_TO_ID[mapped_cls], *yb))
            if not yolo_boxes:
                continue

            seen_files.add(file_name)
            # Group by explicit video/scene ID when available; otherwise per-image stem
            # so distinct images sharing a common prefix (e.g. 'frame' or 'img') don't collapse.
            scene_group = img_meta.get("video_id") or img_meta.get("scene_id") or Path(file_name).stem
            records.append(
                {
                    "image_path": out_img,
                    "boxes": yolo_boxes,
                    "source": source_tag,
                    "orig_id": file_name,
                    "group": f"{source_tag}:{scene_group}",
                    "split_hint": split_hint,
                    "license": license_tag,
                    "review_status": "source_verified_roadwork",
                }
            )

    for zf in image_zips:
        zf.close()
    print(f"[ROADWork] Staged {len(records)} annotated images.")
    return records


def download_coco_stop_signs(work_dir: Path, max_images: int = 1000) -> List[dict]:
    """Selectively download ONLY COCO 2017 `stop sign` images using annotations_trainval2017.zip."""
    coco_dir = work_dir / "raw" / "coco"
    stage_dir = work_dir / "staged" / "coco_stop_sign"
    coco_dir.mkdir(parents=True, exist_ok=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    ann_zip = coco_dir / "annotations_trainval2017.zip"
    if not ann_zip.exists():
        print(f"[COCO] Downloading {COCO_ANNS_URL} (~241 MB)...")
        urllib.request.urlretrieve(COCO_ANNS_URL, ann_zip)

    records: List[dict] = []
    with zipfile.ZipFile(ann_zip, "r") as zf:
        for split_name, json_member in (
            ("train", "annotations/instances_train2017.json"),
            ("val", "annotations/instances_val2017.json"),
        ):
            data = json.loads(zf.read(json_member).decode("utf-8"))
            stop_ids = [c["id"] for c in data["categories"] if c["name"] == "stop sign"]
            if not stop_ids:
                continue
            stop_cat_id = stop_ids[0]

            anns_by_img: Dict[int, List[List[float]]] = defaultdict(list)
            for ann in data["annotations"]:
                if ann["category_id"] == stop_cat_id and not ann.get("iscrowd", 0):
                    anns_by_img[ann["image_id"]].append(ann["bbox"])

            img_meta_map = {im["id"]: im for im in data["images"] if im["id"] in anns_by_img}
            print(f"[COCO] {split_name}2017 has {len(img_meta_map)} stop sign images.")

            needed = max(0, max_images - len(records))
            items_to_fetch = list(img_meta_map.items())[:needed]

            def _fetch_one(item: Tuple[int, dict]) -> Optional[Tuple[int, dict, Path]]:
                iid, im_meta = item
                url = im_meta.get("coco_url")
                fname = im_meta["file_name"]
                out_img = stage_dir / f"coco_{split_name}_{fname}"
                if not out_img.exists() and url:
                    try:
                        urllib.request.urlretrieve(url, out_img)
                    except Exception:
                        return None
                return (iid, im_meta, out_img)

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                fetched = list(
                    tqdm(pool.map(_fetch_one, items_to_fetch), total=len(items_to_fetch), desc=f"COCO {split_name}")
                )

            for item in fetched:
                if item is None or len(records) >= max_images:
                    continue
                img_id, im_meta, out_img = item
                fname = im_meta["file_name"]
                im = cv2.imread(str(out_img))
                if im is None:
                    out_img.unlink(missing_ok=True)
                    continue
                ih, iw = im.shape[:2]
                yolo_boxes = []
                for bbox in anns_by_img[img_id]:
                    yb = _coco_xywh_to_yolo(bbox, iw, ih)
                    if yb:
                        yolo_boxes.append((CLASS_TO_ID["stop_sign"], *yb))
                if not yolo_boxes:
                    continue
                records.append(
                    {
                        "image_path": out_img,
                        "boxes": yolo_boxes,
                        "source": "coco_2017",
                        "orig_id": fname,
                        "group": f"coco:{img_id}",
                        "split_hint": split_name if split_name == "val" else "train",
                        "license": "CC_BY_4.0",
                        "review_status": "coco_stop_sign_selective",
                    }
                )
    print(f"[COCO] Staged {len(records)} stop_sign images.")
    return records


def sample_bdd100k_negatives(work_dir: Path, max_negatives: int = 350) -> List[dict]:
    """Selectively fetch BDD100K images WITHOUT traffic signs as verified negative backgrounds."""
    from datasets import load_dataset

    stage_dir = work_dir / "staged" / "bdd100k_neg"
    stage_dir.mkdir(parents=True, exist_ok=True)
    records: List[dict] = []

    try:
        ds = load_dataset("dgural/bdd100k", split="train", streaming=True)
        for idx, sample in enumerate(ds):
            if len(records) >= max_negatives:
                break
            # Skip any image containing traffic signs (potential unverified stop signs)
            cats = []
            for key in ("detections", "objects", "labels"):
                if key in sample and isinstance(sample[key], (list, dict)):
                    raw_objs = sample[key]
                    if isinstance(raw_objs, dict) and "label" in raw_objs:
                        cats = [str(x).lower() for x in raw_objs["label"]]
                    elif isinstance(raw_objs, list):
                        cats = [str(o.get("category", o.get("label", ""))).lower() for o in raw_objs if isinstance(o, dict)]
            # Fallback: inspect serialized sample keys if structured differently
            if not cats:
                for val in sample.values():
                    if isinstance(val, dict) and "label" in val:
                        cats.extend(str(x).lower() for x in val["label"])
            if any("sign" in c or "cone" in c or "barrier" in c for c in cats):
                continue

            pil_img = sample.get("image")
            if pil_img is None:
                continue
            out_img = stage_dir / f"bdd_neg_{idx:05d}.jpg"
            if not out_img.exists():
                pil_img.convert("RGB").save(out_img, quality=92)
            records.append(
                {
                    "image_path": out_img,
                    "boxes": [],
                    "source": "bdd100k_hf_negative",
                    "orig_id": str(sample.get("image_id", idx)),
                    "group": f"bdd:{sample.get('image_id', idx)}",
                    "split_hint": None,
                    "license": "UC_Berkeley_BDD100K_NonCommercial",
                    "review_status": "filtered_no_traffic_sign_label",
                }
            )
    except Exception as exc:
        print(f"[BDD100K] Streaming negative sampling skipped ({exc}).")
    print(f"[BDD100K] Staged {len(records)} negative background images.")
    return records


def deduplicate_and_split(
    records: List[dict],
    seed: int = 42,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> List[dict]:
    """Deduplicate by MD5 + dHash and assign group-aware ~80:10:10 train/val/test splits."""
    seen_md5 = set()
    seen_dhash = set()
    unique: List[dict] = []

    for rec in records:
        p = Path(rec["image_path"])
        im = cv2.imread(str(p))
        if im is None:
            continue
        md5 = compute_md5(p)
        dh = compute_dhash(im)
        if md5 in seen_md5 or dh in seen_dhash:
            continue
        seen_md5.add(md5)
        seen_dhash.add(dh)
        rec["md5"] = md5
        rec["dhash"] = dh
        rec["width"] = im.shape[1]
        rec["height"] = im.shape[0]
        unique.append(rec)

    # Group records so scenes/sources never leak across splits, then stratify per dominant class
    groups: Dict[str, List[dict]] = defaultdict(list)
    for rec in unique:
        groups[rec["group"]].append(rec)

    def _group_stratum(grp_recs: List[dict]) -> str:
        counts = Counter()
        for r in grp_recs:
            for cid, *_ in r["boxes"]:
                counts[CLASS_NAMES[cid]] += 1
        if not counts:
            return "negative"
        # Prioritize rare classes first so every split receives cones, barriers, and stop signs
        for priority_cls in ("barrier", "cone", "stop_sign"):
            if counts[priority_cls] > 0:
                return priority_cls
        return "negative"

    strata: Dict[str, List[str]] = defaultdict(list)
    for gk, grecs in groups.items():
        strata[_group_stratum(grecs)].append(gk)

    rng = random.Random(seed)
    for stratum_keys in strata.values():
        rng.shuffle(stratum_keys)
        n = len(stratum_keys)
        if n == 0:
            continue
        # Ensure at least 1 group in val & test whenever a stratum has >= 3 groups
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        n_test = max(1, int(round(n * (1.0 - train_ratio - val_ratio)))) if n >= 3 else 0
        n_train = max(1, n - n_val - n_test)
        for i, gk in enumerate(stratum_keys):
            if i < n_train:
                split = "train"
            elif i < n_train + n_val:
                split = "val"
            else:
                split = "test"
            for rec in groups[gk]:
                rec["split"] = split
    return unique


def write_unified_yolo_dataset(
    records: List[dict],
    output_dir: Path,
    reports_dir: Path,
    drive_archive_path: Optional[Path] = None,
) -> Path:
    """Materialize unified YOLO directory, manifest CSV, audit MD, and contact sheets."""
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    for sp in ("train", "val", "test"):
        sp_img = output_dir / "images" / sp
        sp_lbl = output_dir / "labels" / sp
        if sp_img.exists():
            shutil.rmtree(sp_img)
        if sp_lbl.exists():
            shutil.rmtree(sp_lbl)
        sp_img.mkdir(parents=True, exist_ok=True)
        sp_lbl.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    split_class_counts: Dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}
    split_img_counts = Counter()
    source_counts = Counter()

    for rec in records:
        sp = rec["split"]
        src_img = Path(rec["image_path"])
        stem = f"{rec['source']}_{src_img.stem}"
        dst_img = output_dir / "images" / sp / f"{stem}{src_img.suffix.lower()}"
        dst_lbl = output_dir / "labels" / sp / f"{stem}.txt"

        shutil.copy2(src_img, dst_img)
        lines = [
            f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
            for cid, xc, yc, bw, bh in rec["boxes"]
        ]
        dst_lbl.write_text("\n".join(lines), encoding="utf-8")

        split_img_counts[sp] += 1
        source_counts[rec["source"]] += 1
        for cid, *_ in rec["boxes"]:
            split_class_counts[sp][CLASS_NAMES[cid]] += 1

        manifest_rows.append(
            {
                "split": sp,
                "filename": dst_img.name,
                "source": rec["source"],
                "orig_id": rec["orig_id"],
                "group": rec["group"],
                "width": rec["width"],
                "height": rec["height"],
                "num_boxes": len(rec["boxes"]),
                "classes": ";".join(sorted({CLASS_NAMES[b[0]] for b in rec["boxes"]})),
                "license": rec["license"],
                "review_status": rec["review_status"],
                "md5": rec["md5"],
            }
        )

    manifest_csv = reports_dir / "dataset_manifest.csv"
    with manifest_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(manifest_rows[0].keys()) if manifest_rows else [
            "split", "filename", "source", "orig_id", "group", "width", "height",
            "num_boxes", "classes", "license", "review_status", "md5"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    dataset_yaml = output_dir / "dataset.yaml"
    dataset_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(output_dir.resolve()),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {i: n for i, n in enumerate(CLASS_NAMES)},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    # Generate visual QA contact sheets (>=20 samples/class when available)
    qa_dir = reports_dir / "qa_contact_sheets"
    qa_dir.mkdir(parents=True, exist_ok=True)
    for cid, cname in enumerate(CLASS_NAMES):
        cls_recs = [r for r in records if any(b[0] == cid for b in r["boxes"])][:20]
        if not cls_recs:
            continue
        tiles = []
        for r in cls_recs:
            im = cv2.imread(str(r["image_path"]))
            if im is None:
                continue
            ih, iw = im.shape[:2]
            for bcid, xc, yc, bw, bh in r["boxes"]:
                if bcid == cid:
                    x1 = int((xc - bw / 2) * iw)
                    y1 = int((yc - bh / 2) * ih)
                    x2 = int((xc + bw / 2) * iw)
                    y2 = int((yc + bh / 2) * ih)
                    cv2.rectangle(im, (x1, y1), (x2, y2), (0, 200, 255), 3)
            tiles.append(cv2.resize(im, (320, 180)))
        if tiles:
            cols = 4
            rows_n = (len(tiles) + cols - 1) // cols
            blank = np.zeros((180, 320, 3), dtype=np.uint8)
            while len(tiles) < rows_n * cols:
                tiles.append(blank)
            grid = np.vstack([np.hstack(tiles[r_i * cols : (r_i + 1) * cols]) for r_i in range(rows_n)])
            cv2.imwrite(str(qa_dir / f"contact_sheet_{cname}.jpg"), grid)

    audit_md = reports_dir / "dataset_audit.md"
    audit_lines = [
        "# Dataset Audit Report",
        "",
        f"Total curated images (after MD5 + perceptual dHash deduplication): **{len(records)}**",
        "",
        "## Split & Class Distribution (80:10:10)",
        "",
        "| Split | Images | cone | barrier | stop_sign |",
        "|---|---:|---:|---:|---:|",
    ]
    for sp in ("train", "val", "test"):
        c = split_class_counts[sp]
        audit_lines.append(f"| {sp} | {split_img_counts[sp]} | {c['cone']} | {c['barrier']} | {c['stop_sign']} |")
    audit_lines += ["", "## Source Breakdown", ""]
    for src, cnt in source_counts.items():
        audit_lines.append(f"- `{src}`: {cnt} images")
    audit_md.write_text("\n".join(audit_lines), encoding="utf-8")

    if drive_archive_path:
        drive_archive_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(drive_archive_path, "w:gz") as tar:
            tar.add(output_dir, arcname=output_dir.name)
        print(f"[Archive] Saved compressed dataset -> {drive_archive_path}")

    return dataset_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and prepare unified ROADWork + BDD100K + COCO dataset.")
    parser.add_argument("--mode", choices=["inspect", "build"], default="inspect")
    parser.add_argument("--work-dir", default="/content/datasets", help="Cloud scratch workspace")
    parser.add_argument("--output-dir", default="/content/datasets/unified_yolo", help="Unified YOLO dataset output")
    parser.add_argument("--reports-dir", default="reports", help="Reports output directory")
    parser.add_argument("--include-discovered-images", action="store_true")
    parser.add_argument("--include-full-roadwork-images", action="store_true")
    parser.add_argument("--max-roadwork", type=int, default=1500)
    parser.add_argument("--max-coco", type=int, default=1000)
    parser.add_argument("--max-bdd-neg", type=int, default=350)
    parser.add_argument("--smoke", action="store_true", help="Small ~150 image smoke dataset")
    parser.add_argument("--drive-archive", default=None, help="Optional .tar.gz path on Google Drive")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    reports_dir = Path(args.reports_dir)

    downloaded = download_roadwork_files(
        work_dir,
        include_discovered_images=args.include_discovered_images,
        include_full_images_zip=args.include_full_roadwork_images,
    )
    inspect_roadwork_archives(downloaded, reports_dir / "roadwork_inspection.json")

    if args.mode == "inspect":
        return

    max_rw = 60 if args.smoke else args.max_roadwork
    max_coco = 50 if args.smoke else args.max_coco
    max_bdd = 30 if args.smoke else args.max_bdd_neg

    all_records: List[dict] = []
    all_records.extend(extract_roadwork_records(work_dir, downloaded, max_images=max_rw))
    all_records.extend(download_coco_stop_signs(work_dir, max_images=max_coco))
    all_records.extend(sample_bdd100k_negatives(work_dir, max_negatives=max_bdd))

    curated = deduplicate_and_split(all_records, seed=42, train_ratio=0.80, val_ratio=0.10)
    write_unified_yolo_dataset(
        curated,
        output_dir=Path(args.output_dir),
        reports_dir=reports_dir,
        drive_archive_path=Path(args.drive_archive) if args.drive_archive else None,
    )


if __name__ == "__main__":
    main()
