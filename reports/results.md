# Results & Execution Status

## Local Verification (Windows CPU Host — No CUDA GPU)
- **Pytest Suite:** `python -m pytest -v` → **7 passed** in `tests/test_robotvision.py` (class contract & ROADWork exclusion rules, exact pinhole `fy=600, H=0.5, h=200 -> Z=1.5 m`, off-axis radial distance, resized intrinsics invariance, invalid/small/truncated/uncalibrated `Distance N/A` + JSONL `null`, cross-split leakage detection, reference calibration + ground-plane BEV homography excluding `stop_sign`, and `.pt` image + `.mp4` video smoke integration).
- **Cloud Dataset & GPU Training Status:** Pending execution of `notebooks/01_train_evaluate_colab.ipynb` in a Google Colab CUDA GPU runtime to curate ROADWork + BDD100K + selective COCO 2017 (`~3,000` images), fine-tune `YOLO11n`, export train-calibrated Static INT8 ONNX, and populate `reports/dataset_manifest.csv`, `reports/dataset_audit.md`, `reports/detection_metrics.csv`, and `reports/benchmark.csv`.
