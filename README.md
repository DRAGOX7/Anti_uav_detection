

# 🛡️ Anti-UAV Drone Detection & Tracking System

**Course:** AI447 Computer Vision — Spring 2025-2026
**Task:** Developing a Computer Vision Deep Learning-based System

---

## Overview

Real-time detection, classification, and tracking of hostile UAVs (drones) in RGB video and images using YOLOv11, Faster R-CNN, and ByteTrack. Full MLOps pipeline with MLflow experiment tracking, CI/CD via GitHub Actions, and a 4-page Streamlit interface.

| Component                  | Detail                                                   |
| -------------------------- | -------------------------------------------------------- |
| **Primary architecture**   | YOLOv11-S (one-stage CNN)                                |
| **Secondary architecture** | Faster R-CNN, ResNet-50 FPN (two-stage CNN)              |
| **Baseline**               | YOLOv8-S                                                 |
| **Tracker**                | ByteTrack (bonus +5 marks)                               |
| **Training data**          | DUT Anti-UAV (5,200) + Roboflow (6,528)                  |
| **Experiment tracking**    | MLflow                                                   |
| **CI/CD**                  | GitHub Actions (lint → security → test → build → deploy) |

---
## live video


https://github.com/user-attachments/assets/f95b85e9-981c-4a73-9e6e-ff66ce48a900













## Quick start

### 1. Clone and install

```bash
git clone https://github.com/your-org/anti-uav-detection.git
cd anti-uav-detection
make setup                      # pip install -r requirements.txt + pre-commit
```

### 2. Download dataset

```bash
# DUT Anti-UAV only (free, no API key needed)
make download

# DUT + Roboflow (needs API key)
export ROBOFLOW_API_KEY=your_key_here
make download-all
```

> **Manual download:** If the automated download fails, visit
> https://github.com/wangdongdut/DUT-Anti-UAV and follow their instructions.
> Place the zip at `data/raw/dut_anti_uav/DUT-Anti-UAV-Detection.zip`
> then re-run `make download`.

### 3. Create data splits

```bash
make split-dut-fixed            # keeps the official DUT val/test splits, seed=42
```

### 4. Train models

```bash
# Train YOLOv11 (all 3 HP combos sequentially)
make train-yolo-all

# Train the YOLOv8 baseline
make train-yolov8

# Or train a single config
python -m src.training.train --config configs/yolov11_hp3.yaml
```

Faster R-CNN is trained in `notebooks/04_FasterRCNN_Training.ipynb`.

### 5. Launch MLflow UI

```bash
make mlflow                     # http://localhost:5000
```

### 6. Launch Streamlit app

```bash
make app                        # http://localhost:8501
```

### 7. Run the full stack with Docker

```bash
docker-compose -f docker/docker-compose.yml up
# → Streamlit: http://localhost:8501
# → MLflow:    http://localhost:5000
```

---

## Project structure

```
anti-uav-detection/
│
├── notebooks/
│   ├── 01_EDA_and_DataPrep.ipynb       
│   ├── 02_Preprocessing.ipynb
│   ├── 03_YOLOv11_Training (1).ipynb
│   ├── 04_FasterRCNN_Training.ipynb
│   ├── 05_YOLOv8_Baseline.ipynb
│   ├── 06_Tracking_ByteTrack.ipynb
│   ├── 07_Hyperparameter_Tuning.ipynb
│   └── 08_Final_Evaluation.ipynb
│
├── src/
│   ├── data/
│   │   ├── download_dataset.py         Dataset download + format conversion
│   │   └── split_data.py               Train/val/test splits
│   ├── training/
│   │   ├── train.py                    CLI entry point (YOLO models)
│   │   ├── mlflow_callbacks.py         Per-epoch MLflow logging
│   │   └── hyperparams.py              TrainingConfig dataclass + YAML loader
│   ├── models/
│   │   ├── mobilevit_yolo.py           MobileViT + YOLO experiment
│   │   └── tracker/bytetrack.py        ByteTrack integration
│   └── evaluation/
│       └── evaluate.py                 Test set evaluation (mAP, precision, recall, F1)
│
├── app/
│   ├── streamlit_app.py                Main app with sidebar navigation
│   └── pages/
│       ├── image_detection.py          Page 1: image upload + inference
│       ├── video_tracking.py           Page 2: video + ByteTrack 
│       ├── model_comparison.py         Page 3: side-by-side MLflow comparison
│       └── mlflow_dashboard.py         Page 4: full experiment browser
│
├── configs/                            9 YAML files (3 archs × 3 HP combos)
│   ├── yolov11_hp1.yaml  hp2.yaml  hp3.yaml
│   ├── fasterrcnn_hp1.yaml  hp2.yaml  hp3.yaml
│   └── yolov8_hp1.yaml   hp2.yaml  hp3.yaml
│
├── tests/
│   ├── unit/test_data_pipeline.py      12 unit tests (offline, no GPU)
│   └── integration/                    End-to-end pipeline tests
│
├── docker/
│   ├── Dockerfile.serve                Streamlit serving image
│   └── docker-compose.yml              App + MLflow local stack
│
├── .github/workflows/
│   ├── ci.yml                          Lint → security → test → build
│   ├── cd.yml                          Deploy on merge to main
│   └── model-eval.yml                  Auto-promote best model
│
├── Makefile                            All commands in one place
├── pyproject.toml                      ruff + pytest + bandit config
├── requirements.txt                    Production dependencies
├── requirements-dev.txt                Dev + CI dependencies
└── generate_configs.py                 Older config generator (RT-DETR / YOLOv8-M, not used in the results)
```

---

## Hyperparameter configurations

All 3 HP combos per architecture are defined in `configs/`.

**YOLOv11-S and YOLOv8-S**

| Combo | Optimizer | LR   | Batch | ImgSz | Mosaic | Mixup | Purpose  |
| ----- | --------- | ---- | ----- | ----- | ------ | ----- | -------- |
| HP1   | SGD       | 1e-2 | 16    | 640   | ✓      | ✗     | Baseline |
| HP2   | AdamW     | 1e-3 | 16    | 640   | ✓      | ✓     | Tuning   |
| HP3   | AdamW     | 1e-3 | 4     | 1280  | ✓      | ✓     | **Best** |

**Faster R-CNN**

| Combo | Optimizer | LR   | Batch | ImgSz | Mosaic | Mixup | Purpose  |
| ----- | --------- | ---- | ----- | ----- | ------ | ----- | -------- |
| HP1   | SGD       | 1e-3 | 4     | 640   | ✗      | ✗     | Baseline |
| HP2   | AdamW     | 1e-4 | 4     | 640   | ✓      | ✗     | Tuning   |
| HP3   | AdamW     | 1e-4 | 4     | 1024  | ✓      | ✗     | **Best** |

---

## Dataset

| Split         | Source                     | Images    |
| ------------- | -------------------------- | --------- |
| Train         | DUT Anti-UAV + Roboflow    | 11,728    |
| Val           | DUT official split         | 2,600     |
| Test          | DUT official split         | 2,200     |
| Tracking eval | DUT RGB video sequences    | 10 videos, first labelled frame only |

---

## MLOps pipeline

```
Code push → GitHub Actions CI:
  ① ruff lint + format check
  ② bandit SAST + safety CVE scan + pip-audit
  ③ pytest unit tests (60%+ coverage required)
  ④ Docker build check

Merge to main → CD:
  ⑤ Pull best model from MLflow Registry
  ⑥ docker build + push to GHCR
  ⑦ Deploy Streamlit container
  ⑧ Health check

After training → model-eval.yml:
  ⑨ Compare new run vs current Production model
  ⑩ Auto-promote if mAP50 improves > 1%
```

---

## Running tests

```bash
make test                   # full test suite with coverage
make test-unit              # unit tests only (no GPU required)
make security               # bandit + safety + pip-audit
make lint                   # ruff check
```

---

## Limitations

- Single-class detection (drone vs background). Multi-class (drone type) is left as future work.
- RGB-only training; IR/thermal footage requires domain adaptation or re-training.
- ByteTrack requires consistent frame rate — degraded performance on very low FPS video.
- Tiny targets (<0.5% image area) remain challenging even at 1280px resolution.

---

## References

[1] Zhao et al., "Vision-Based Anti-UAV Detection and Tracking," IEEE TITS 2022.
[2] Wang et al., "YOLOv11: Advances in Real-Time Object Detection," Ultralytics 2024.
[3] Ren et al., "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks," NeurIPS 2015.
[4] Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box," ECCV 2022.
[5] Jiang et al., "Anti-UAV: A Large-Scale Benchmark for Vision-Based UAV Tracking," IEEE TMM 2023.
