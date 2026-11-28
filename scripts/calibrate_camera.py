"""Camera calibration utility (OpenCV chessboard or reference-object focal estimation)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

from robotvision.geometry import (
    calibrate_from_chessboard,
    calibrate_from_reference_measurements,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate camera intrinsics and save YAML.")
    parser.add_argument("--mode", choices=["chessboard", "reference"], required=True)
    parser.add_argument("--images-dir", default=None, help="Directory of chessboard calibration images")
    parser.add_argument("--cols", type=int, default=9, help="Inner chessboard corners (columns)")
    parser.add_argument("--rows", type=int, default=6, help="Inner chessboard corners (rows)")
    parser.add_argument("--square-m", type=float, default=0.025, help="Chessboard square size (meters)")
    parser.add_argument(
        "--samples",
        nargs="+",
        default=[],
        help="For reference mode: entries formatted as h_px:z_m:H_m (e.g. 200:1.5:0.5)",
    )
    parser.add_argument("--width", type=int, default=1280, help="Frame width (reference mode)")
    parser.add_argument("--height", type=int, default=720, help="Frame height (reference mode)")
    parser.add_argument("--calibration-id", default="camera_calibrated")
    parser.add_argument("--output", default="configs/camera.calibrated.yaml")
    args = parser.parse_args()

    if args.mode == "chessboard":
        if not args.images_dir:
            raise ValueError("--images-dir is required for chessboard mode.")
        imgs = sorted(
            p for p in Path(args.images_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        cal = calibrate_from_chessboard(
            imgs,
            board_cols=args.cols,
            board_rows=args.rows,
            square_size_m=args.square_m,
            calibration_id=args.calibration_id,
        )
    else:
        parsed: List[Tuple[float, float, float]] = []
        for s in args.samples:
            h_px, z_m, obj_h = [float(x) for x in s.split(":")]
            parsed.append((h_px, z_m, obj_h))
        cal = calibrate_from_reference_measurements(
            parsed,
            image_width=args.width,
            image_height=args.height,
            calibration_id=args.calibration_id,
        )

    cal.to_yaml(args.output)
    print(f"Saved calibration ({cal.calibration_method}) -> {args.output}")
    print(f"fx={cal.fx:.2f}, fy={cal.fy:.2f}, cx={cal.cx:.2f}, cy={cal.cy:.2f}, rms={cal.reprojection_rms_px}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
