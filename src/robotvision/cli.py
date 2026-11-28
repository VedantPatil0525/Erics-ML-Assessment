"""Command-line interface for robotvision inference (`python -m robotvision.cli`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from robotvision.config import CameraCalibration, ObjectsCatalog
from robotvision.detector import DetectorBackend
from robotvision.pipeline import PerceptionPipeline

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="robotvision.cli",
        description="Detect cones, barriers, and stop signs with metric distance estimation.",
    )
    parser.add_argument("--source", required=True, help="Image path, video path, or webcam index (e.g. 0)")
    parser.add_argument("--weights", required=True, help="Path to .pt or .onnx model weights")
    parser.add_argument("--camera", default="configs/camera.example.yaml", help="Camera calibration YAML")
    parser.add_argument("--objects", default="configs/objects.yaml", help="Object dimensions YAML")
    parser.add_argument("--device", default="cpu", help="'cpu' or GPU index (e.g. '0')")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument(
        "--method",
        default="pinhole_height",
        choices=["pinhole_height", "ground_plane"],
        help="Geometry distance estimation method",
    )
    parser.add_argument("--min-box-px", type=float, default=12.0, help="Minimum box side length in pixels")
    parser.add_argument("--strict-calibrated", action="store_true", help="Return Distance N/A if camera is uncalibrated")
    parser.add_argument("--show-conf", action="store_true", help="Display detection confidence on boxes")
    parser.add_argument("--show", action="store_true", help="Display OpenCV window interactively")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit for video/webcam")
    parser.add_argument("--output", default="outputs/cli_run", help="Directory for annotated outputs and JSONL")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        camera = CameraCalibration.from_yaml(args.camera)
        objects = ObjectsCatalog.from_yaml(args.objects)
        detector = DetectorBackend(
            weights_path=args.weights,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
        )
        pipeline = PerceptionPipeline(
            detector=detector,
            camera=camera,
            objects=objects,
            geometry_method=args.method,
            min_box_px=args.min_box_px,
            strict_calibrated=args.strict_calibrated,
            show_conf=args.show_conf,
        )
        src_str = str(args.source)
        if src_str.isdigit():
            res = pipeline.run_video_or_stream(
                int(src_str), args.output, show=args.show, max_frames=args.max_frames
            )
        elif Path(src_str).suffix.lower() in IMAGE_EXTS:
            res = pipeline.run_image(src_str, args.output, show=args.show)
        else:
            res = pipeline.run_video_or_stream(
                src_str, args.output, show=args.show, max_frames=args.max_frames
            )
        print(json.dumps(res, indent=2))
        return 0
    except Exception as exc:
        print(f"[robotvision.cli] Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
