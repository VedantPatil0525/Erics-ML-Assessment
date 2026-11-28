# Data Directory

Raw datasets (`BDD100K`, `ROADWork`, `COCO 2017`) and prepared YOLO splits are **never** stored on the local machine or committed to Git.

All dataset acquisition, deduplication, 80:10:10 splitting, and audit generation execute inside Google Colab (`/content/datasets/`) and persist compressed archives to Google Drive using `scripts/prepare_dataset.py` and `notebooks/01_train_evaluate_colab.ipynb`.
