"""Central configuration dataclasses and YAML loaders."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

import yaml

CLASS_NAMES = ("cone", "barrier", "stop_sign")
CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

DEFAULT_DISPLAY_NAMES: Dict[str, str] = {
    "cone": "Cone",
    "barrier": "Barrier",
    "stop_sign": "Stop Sign",
}


@dataclass
class ObjectDimensions:
    """Physical object dimensions in meters."""

    height: float
    width: float


@dataclass
class CameraConfig:
    """Pinhole camera intrinsics, mounting extrinsics, and class size priors."""

    image_width: int = 1280
    image_height: int = 720
    fx: float = 1050.0
    fy: float = 1050.0
    cx: float = 640.0
    cy: float = 360.0
    camera_height_m: float = 1.25
    pitch_deg: float = 2.0
    stereo_baseline_m: float = 0.12
    object_dimensions: Dict[str, ObjectDimensions] = field(
        default_factory=lambda: {
            "cone": ObjectDimensions(height=0.70, width=0.38),
            "barrier": ObjectDimensions(height=0.85, width=1.60),
            "stop_sign": ObjectDimensions(height=0.75, width=0.75),
        }
    )
    display_names: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_DISPLAY_NAMES))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CameraConfig":
        """Load CameraConfig from a YAML file."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        cam = data.get("camera", {})
        dims_raw = data.get("object_dimensions_m", {})
        dims = {
            k: ObjectDimensions(height=float(v["height"]), width=float(v["width"]))
            for k, v in dims_raw.items()
        }
        disp = data.get("display_names", dict(DEFAULT_DISPLAY_NAMES))
        return cls(
            image_width=int(cam.get("image_width", 1280)),
            image_height=int(cam.get("image_height", 720)),
            fx=float(cam.get("fx", 1050.0)),
            fy=float(cam.get("fy", 1050.0)),
            cx=float(cam.get("cx", 640.0)),
            cy=float(cam.get("cy", 360.0)),
            camera_height_m=float(cam.get("camera_height_m", 1.25)),
            pitch_deg=float(cam.get("pitch_deg", 2.0)),
            stereo_baseline_m=float(cam.get("stereo_baseline_m", 0.12)),
            object_dimensions=dims or cls().object_dimensions,
            display_names=disp,
        )
