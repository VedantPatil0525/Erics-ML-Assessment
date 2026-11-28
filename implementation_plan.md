# Implementation Plan — Robotics Object Detection, Metric Distance Estimation & Edge Optimization

This repository implements the execution plan for 3-class robotics perception (`cone`, `barrier`, `stop_sign`), calibrated monocular geometry, edge optimization (ONNX FP32 / Static INT8 PTQ / reduced resolution), and Google Colab GPU training on curated **ROADWork**, **BDD100K**, and selective **COCO 2017** data.

See [README.md](README.md), [notebooks/01_train_evaluate_colab.ipynb](notebooks/01_train_evaluate_colab.ipynb), and `scripts/` for the full reproducible workflow.
