# Weights Manifest

Large model checkpoints (`.pt`, `.onnx`) are intentionally excluded from Git via `.gitignore`.
Retrieve or regenerate artifacts via Google Colab (`notebooks/01_train_evaluate_colab.ipynb`) or `scripts/train.py` and `scripts/export.py`.

| Artifact | Purpose | Source / Command | Expected SHA256 |
|---|---|---|---|
| `yolo11n.pt` | COCO-pretrained YOLO11n initialization | `https://huggingface.co/Ultralytics/YOLO11` | Auto-verified by Ultralytics |
| `weights/best.pt` | Fine-tuned 3-class Colab GPU checkpoint | `scripts/train.py --config configs/train.yaml` | Populated after Colab training |
| `weights/best_fp32.onnx` | Exported ONNX FP32 (`batch=1`, `imgsz=640`) | `scripts/export.py --weights weights/best.pt` | Populated after Colab export |
| `weights/best_int8.onnx` | Static INT8 PTQ ONNX (calibrated on train images) | `scripts/export.py --weights weights/best.pt` | Populated after Colab export |
