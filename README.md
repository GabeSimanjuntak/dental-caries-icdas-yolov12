# Dental Caries Detection Using YOLOv12 and EfficientNet-B0

Research project for dental caries detection and ICDAS severity grading using a YOLOv12-based object detection model with an EfficientNet-B0 backbone and a PANet-style detection head.

## Research Objectives

- Develop a dental caries detection model based on ICDAS categories.
- Investigate the effect of additional training data.
- Evaluate image augmentation and image enhancement.
- Evaluate detection and ordinal classification performance.
- Apply model compression for potential mobile deployment.

## Model Architecture

| Component | Configuration |
|---|---|
| Detection framework | YOLOv12 |
| Model scale | Nano |
| Backbone | EfficientNet-B0 |
| Feature aggregation | PANet-style head |
| Number of classes | 7 |
| Input resolution | 640 × 640 |
| Task | Object Detection |

ICDAS classes: D0, D1, D2, D3, D4, D5, and D6.

Model configuration:
`configs/models/yolov12n_efficientnetb0_panet.yaml`

## Dataset Configurations

| Configuration | Description |
|---|---|
| C0 | Original baseline dataset |
| C1 | C0 with 532 additional training images selected to strengthen D1–D2 representation |
| C2 | C1 with offline data augmentation |
| C3 | C2 with CLAHE image enhancement |

The additional 532 images were selected based on the presence of at least one D1 or D2 annotation. Other annotations in the selected images were retained.

### C1 Dataset Distribution

| Split | Images |
|---|---:|
| Training | 3,760 |
| Validation | 939 |
| Testing | 450 |
| Total | 5,149 |

Dataset files are not included in this repository.

C1 Roboflow project:
https://app.roboflow.com/gabe-simanjuntak/dental-caries-icdas-merged-c1-etuqu/1

Dataset access, licensing, and image redistribution permissions should be checked before reuse.

## Project Structure

    dental-caries-icdas-yolov12/
    ├── configs/
    │   └── models/
    ├── scripts/
    ├── docs/
    ├── results/
    │   └── summaries/
    ├── README.md
    ├── requirements.txt
    └── .gitignore

## Installation

Create a virtual environment:

    python -m venv .venv
    source .venv/bin/activate

Install PyTorch and TorchVision separately using versions compatible with the target CUDA environment.

Install the remaining dependencies:

    pip install -r requirements.txt

### Tested Environment

| Package | Version |
|---|---|
| PyTorch | 2.14.0+cu126 |
| TorchVision | 0.29.0+cu126 |
| Ultralytics | 8.4.199 |
| NumPy | 2.5.4 |
| OpenCV | 5.0.0.93 |
| PyYAML | 6.0.3 |
| Torch-Pruning | 1.6.1 |
| ONNX | 1.23.2 |
| ONNX Runtime | 1.32.0 |

## Dataset Preparation

Dataset preparation scripts:

- `scripts/build_c0_c1.py`
- `scripts/build_c2.py`
- `scripts/build_c3.py`

The scripts expect dataset files under `datasets/experiments/`.

C2 is generated from C1, while C3 is generated from C2. Dataset paths must be configured for the local environment.

## Model Training

| Configuration | Training Script |
|---|---|
| C0 | `scripts/train_final.py` |
| C1 | `scripts/train_c1.py` |
| C2 | `scripts/train_c2.py` |
| C3 | `scripts/train_c3.py` |

Example for C0:

    python scripts/train_final.py

### Revision Multi-Seed Training

`scripts/train_revision_multiseed.py` supports C0 and C2, seeds 123 and 456, and augmentation settings `none` and `yolo`.

Example:

    python scripts/train_revision_multiseed.py --config C0 --seed 123 --augmentation none

Long-running training should be run inside `tmux` or another persistent terminal session.

## Model Evaluation

Evaluation scripts include:

- `scripts/evaluate_bab4_all.py`
- `scripts/evaluate_ordinal_final_training.py`
- `scripts/evaluate_final_test_c0_pruning.py`
- `scripts/evaluate_c0_onnx_conf025_iou050.py`

The research evaluates detection performance using precision, recall, F1-score, and mean Average Precision (mAP), alongside ordinal ICDAS evaluation.

Evaluation requires the corresponding datasets and trained model files.

## Model Compression and ONNX

The compression pipeline includes:

1. Structured pruning.
2. Fine-tuning of pruned models.
3. ONNX model export.
4. INT8 quantization.

| Process | Script |
|---|---|
| Structured pruning | `scripts/prune_c0_panet.py` |
| Fine-tuning | `scripts/finetune_c0_panet_pruned.py` |
| ONNX export | `scripts/export_c0_onnx_finetuned_corrected.py` |
| INT8 quantization | `scripts/quantize_c0_int8_finetuned_corrected.py` |

Exported ONNX models are intended for subsequent mobile inference and performance evaluation.

## Mobile Deployment

The mobile benchmarking application is maintained in a separate repository. This repository focuses on model research, training, evaluation, and compression.

## Reproducibility

- Training scripts define random seeds and experiment configurations.
- Training, validation, and testing splits are kept separate.
- Dataset files, model checkpoints, and large experiment outputs are not included in this repository.
- Local dataset paths may need adjustment before running the scripts.

## Disclaimer

This repository is intended for academic research and experimentation. The model is not a clinically validated dental diagnostic system.
