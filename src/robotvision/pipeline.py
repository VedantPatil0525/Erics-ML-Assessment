"""End-to-end perception pipeline for images, recorded videos, and webcam streams."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from robotvision.annotate import draw_annotations
from robotvision.config import CameraCalibration, ObjectsCatalog
from robotvision.detector import DetectorBackend
from robotvision.geometry import DetectionRecord, estimate_distance, undistort_frame


class PerceptionPipeline:
    """Runs detection, undistortion, metric distance estimation, annotation, and JSONL logging."""

    def __init__(
        self,
        detector: DetectorBackend,
        camera: CameraCalibration,
        objects: ObjectsCatalog,
        geometry_method: str = "pinhole_height",
        min_box_px: float = 12.0,
        strict_calibrated: bool = False,
        show_conf: bool = False,
    ) -> None:
        self.detector = detector
        self.camera = camera
        self.objects = objects
        self.geometry_method = geometry_method
        self.min_box_px = min_box_px
        self.strict_calibrated = strict_calibrated
        self.show_conf = show_conf

    def process_frame(
        self, frame_bgr: np.ndarray, processing_fps: Optional[float] = None
    ) -> Tuple[np.ndarray, List[DetectionRecord]]:
        """Process a single BGR frame and return (annotated_bgr, DetectionRecord list)."""
        work_frame, active_cam = undistort_frame(frame_bgr, self.camera)
        dets = self.detector.predict(work_frame)
        for det in dets:
            estimate_distance(
                det,
                camera=active_cam,
                objects=self.objects,
                frame_shape=work_frame.shape[:2],
                method=self.geometry_method,
                min_box_px=self.min_box_px,
                strict_calibrated=self.strict_calibrated,
            )
        annotated = draw_annotations(
            work_frame, dets, show_conf=self.show_conf, processing_fps=processing_fps
        )
        return annotated, dets

    @staticmethod
    def write_jsonl_record(
        fp,
        frame_index: int,
        timestamp_s: float,
        detections: List[DetectionRecord],
        processing_fps: Optional[float] = None,
    ) -> None:
        payload = {
            "frame_index": frame_index,
            "timestamp_s": round(float(timestamp_s), 4),
            "processing_fps": round(float(processing_fps), 2) if processing_fps is not None else None,
            "detections": [d.to_json_dict() for d in detections],
        }
        fp.write(json.dumps(payload, allow_nan=False) + "\n")

    def run_image(self, image_path: str | Path, output_dir: str | Path, show: bool = False) -> Dict[str, str]:
        """Run pipeline on a single image file and write annotated image + JSONL."""
        img_path = Path(image_path)
        if not img_path.exists():
            raise FileNotFoundError(f"Input image not found: {img_path}")
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise ValueError(f"Unable to decode image file: {img_path}")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        annotated, dets = self.process_frame(frame)
        elapsed = max(1e-6, time.perf_counter() - t0)
        proc_fps = 1.0 / elapsed

        out_img = out_dir / f"annotated_{img_path.name}"
        out_jsonl = out_dir / f"{img_path.stem}_detections.jsonl"
        cv2.imwrite(str(out_img), annotated)
        with out_jsonl.open("w", encoding="utf-8") as f:
            self.write_jsonl_record(f, 0, 0.0, dets, processing_fps=proc_fps)

        if show:
            cv2.imshow("robotvision", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return {"annotated_image": str(out_img), "jsonl": str(out_jsonl), "detections": str(len(dets))}

    def run_video_or_stream(
        self,
        source: str | int,
        output_dir: str | Path,
        show: bool = False,
        max_frames: Optional[int] = None,
    ) -> Dict[str, object]:
        """Run pipeline on recorded video file or live webcam index (0)."""
        is_webcam = isinstance(source, int) or (isinstance(source, str) and source.isdigit())
        cap_source = int(source) if is_webcam else str(source)
        if not is_webcam and not Path(str(source)).exists():
            raise FileNotFoundError(f"Input video not found: {source}")

        cap = cv2.VideoCapture(cap_source)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video/webcam source: {source}")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or src_fps <= 1.0 or not np.isfinite(src_fps):
            src_fps = 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.camera.image_width
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.camera.image_height

        stem = "webcam" if is_webcam else Path(str(source)).stem
        out_video = out_dir / f"annotated_{stem}.mp4"
        out_jsonl = out_dir / f"{stem}_detections.jsonl"

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video), fourcc, float(src_fps), (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open VideoWriter for codec mp4v at {out_video}")

        frame_idx = 0
        total_proc_time = 0.0
        total_dets = 0

        try:
            with out_jsonl.open("w", encoding="utf-8") as jf:
                while True:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    t0 = time.perf_counter()
                    current_fps = (frame_idx / total_proc_time) if total_proc_time > 0 else None
                    annotated, dets = self.process_frame(frame, processing_fps=current_fps)
                    dt = time.perf_counter() - t0
                    total_proc_time += dt
                    inst_fps = (frame_idx + 1) / max(1e-6, total_proc_time)

                    writer.write(annotated)
                    self.write_jsonl_record(
                        jf,
                        frame_index=frame_idx,
                        timestamp_s=frame_idx / float(src_fps),
                        detections=dets,
                        processing_fps=inst_fps,
                    )
                    total_dets += len(dets)
                    frame_idx += 1

                    if show:
                        cv2.imshow("robotvision", annotated)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    if max_frames is not None and frame_idx >= max_frames:
                        break
        finally:
            cap.release()
            writer.release()
            if show:
                cv2.destroyAllWindows()

        mean_proc_fps = frame_idx / max(1e-6, total_proc_time) if frame_idx > 0 else 0.0
        return {
            "annotated_video": str(out_video),
            "jsonl": str(out_jsonl),
            "frames_processed": frame_idx,
            "source_fps": round(float(src_fps), 2),
            "measured_processing_fps": round(float(mean_proc_fps), 2),
            "total_detections": total_dets,
        }
