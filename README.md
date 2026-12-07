# Unified Image Analysis System

**Multi-task image AI desktop application.**

## Overview

A diploma-level PyQt5 application developed by Gouri Abhinash for image classification, recognition and anomaly detection.

## Key Features

| Capability | Description |
| --- | --- |
| Classification | CIFAR-100 image classes |
| Recognition | CNN-based recognition pipeline |
| Anomaly detection | Autoencoder with MSE threshold |
| Preprocessing | Resizes images to 32 × 32 pixels |
| Interface | Separate result panels in PyQt5 |

## Project Structure

```text
src/
├── app.py
├── models/
│   ├── image_classification.py
│   ├── image_recognition.py
│   └── anomaly_detection.py
├── saved_models/
│   ├── classification_models_combined.pth
│   ├── recognition_models_combined.pth
│   └── autoencoder_models_combined.pth
└── requirements.txt
```

## Getting Started

From `src/`, install dependencies with `pip install -r requirements.txt` and run `python app.py`. Ensure the model weights are available in the expected locations.

## Status

Academic prototype; model performance has not been independently verified.
