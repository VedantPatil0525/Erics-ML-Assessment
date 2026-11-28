"""Configuration schemas and YAML loaders for camera calibration and object dimensions."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml


@dataclass
class CameraCalibration:
    """Pinhole camera intrinsics, distortion coefficients, and mounting geometry."""

    calibration_id: str = "example_estimated_720p"
    calibrated: bool = False
    calibration_method: str = "assumed_fov_estimate"
    image_width: int = 1280
    image_height: int = 720
    fx: float = 1050.0
    fy: float = 1050.0
    cx: float = 640.0
    cy: float = 360.0
    dist_coeffs: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    reprojection_rms_px: Optional[float] = None
    camera_height_m: float = 1.25
    pitch_deg: float = 2.0

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CameraCalibration":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if "camera" in data and isinstance(data["camera"], dict):
            data = data["camera"]
        return cls(
            calibration_id=str(data.get("calibration_id", Path(path).stem)),
            calibrated=bool(data.get("calibrated", False)),
            calibration_method=str(data.get("calibration_method", "unspecified")),
            image_width=int(data.get("image_width", 1280)),
            image_height=int(data.get("image_height", 720)),
            fx=float(data.get("fx", 1050.0)),
            fy=float(data.get("fy", 1050.0)),
            cx=float(data.get("cx", 640.0)),
            cy=float(data.get("cy", 360.0)),
            dist_coeffs=[float(v) for v in data.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0, 0.0])],
            reprojection_rms_px=(
                float(data["reprojection_rms_px"])
                if data.get("reprojection_rms_px") is not None
                else None
            ),
            camera_height_m=float(data.get("camera_height_m", 1.25)),
            pitch_deg=float(data.get("pitch_deg", 2.0)),
        )

    def to_yaml(self, path: str | Path) -> None:
        payload = {
            "calibration_id": self.calibration_id,
            "calibrated": self.calibrated,
            "calibration_method": self.calibration_method,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "fx": round(self.fx, 4),
            "fy": round(self.fy, 4),
            "cx": round(self.cx, 4),
            "cy": round(self.cy, 4),
            "dist_coeffs": [round(float(v), 6) for v in self.dist_coeffs],
            "reprojection_rms_px": (
                round(self.reprojection_rms_px, 4)
                if self.reprojection_rms_px is not None
                else None
            ),
            "camera_height_m": self.camera_height_m,
            "pitch_deg": self.pitch_deg,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


@dataclass
class ObjectDimensionSpec:
    """Physical size specification and uncertainty bounds for one target class."""

    class_name: str
    display_name: str
    nominal_height_m: float
    min_height_m: Optional[float] = None
    max_height_m: Optional[float] = None
    assumed: bool = True
    ground_contact: bool = True
    source: str = ""
    notes: str = ""


@dataclass
class ObjectsCatalog:
    """Collection of per-class physical object dimensions."""

    classes: Dict[str, ObjectDimensionSpec] = field(default_factory=dict)

    @classmethod
    def default(cls) -> "ObjectsCatalog":
        return cls(
            classes={
                "cone": ObjectDimensionSpec(
                    "cone", "Cone", 0.70, 0.45, 0.90, assumed=True, ground_contact=True
                ),
                "barrier": ObjectDimensionSpec(
                    "barrier", "Barrier", 0.85, 0.70, 1.10, assumed=True, ground_contact=True
                ),
                "stop_sign": ObjectDimensionSpec(
                    "stop_sign", "Stop Sign", 0.75, 0.60, 0.90, assumed=True, ground_contact=False
                ),
            }
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ObjectsCatalog":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        classes_raw = raw.get("classes", raw)
        parsed: Dict[str, ObjectDimensionSpec] = {}
        for name, item in classes_raw.items():
            parsed[name] = ObjectDimensionSpec(
                class_name=name,
                display_name=str(item.get("display_name", name.replace("_", " ").title())),
                nominal_height_m=float(item["nominal_height_m"]),
                min_height_m=(
                    float(item["min_height_m"]) if item.get("min_height_m") is not None else None
                ),
                max_height_m=(
                    float(item["max_height_m"]) if item.get("max_height_m") is not None else None
                ),
                assumed=bool(item.get("assumed", True)),
                ground_contact=bool(item.get("ground_contact", name != "stop_sign")),
                source=str(item.get("source", "")),
                notes=str(item.get("notes", "")),
            )
        return cls(classes=parsed)
