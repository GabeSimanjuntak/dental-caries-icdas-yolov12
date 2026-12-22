
<div align="center">

# Dental Caries Detection Using YOLOv12

### ICDAS-Based Detection with EfficientNet-B0 and PANet

A deep learning research project focused on dental caries detection and severity grading using a YOLOv12-based object detection architecture, with dataset optimization, model compression, and mobile deployment evaluation.

![Python](https://img.shields.io/badge/Python-Deep_Learning-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14.0-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.199-111F68)
![ONNX](https://img.shields.io/badge/Model-ONNX-005CED)
![ICDAS](https://img.shields.io/badge/Classification-ICDAS-16865A)
![Research](https://img.shields.io/badge/Project-Academic_Research-7952B3)

**Deep Learning | Computer Vision | Medical Imaging | Model Optimization**

</div>

---

## Overview

This project investigates the development and optimization of an automated dental caries detection model based on the International Caries Detection and Assessment System (ICDAS).

The proposed architecture combines YOLOv12 with an EfficientNet-B0 backbone and PANet-style multi-scale feature aggregation to detect dental caries and identify their severity across seven ICDAS categories.

The research covers dataset improvement, image augmentation, image enhancement, model training, ordinal evaluation, structured pruning, quantization, and ONNX-based mobile deployment evaluation.

## Research Objectives

- Develop a YOLOv12-based dental caries detection model using ICDAS categories D0–D6.
- Investigate the contribution of additional training images to class representation.
- Evaluate offline augmentation and CLAHE image enhancement.
- Analyze detection performance and ordinal ICDAS classification.
- Reduce model complexity through structured pruning and quantization.
- Evaluate optimized models for mobile inference.

## Model Architecture

| Component | Configuration |
|:---|:---|
| Detection framework | YOLOv12 |
| Model scale | Nano (YOLOv12n) |
| Backbone | EfficientNet-B0 |
| Feature aggregation | PANet-style multi-scale head |
| Detection head | YOLO detection head |
| Number of classes | 7 |
| Input resolution | 640 × 640 |
| Task | Object detection |

### Architecture Overview

The model uses EfficientNet-B0 to extract multi-scale visual features. Feature maps are projected to detection channels and processed through an upsampling and feature-concatenation head before the final detection layer.

```mermaid
flowchart TD
    A["Input Dental Image"] --> B["EfficientNet-B0 Backbone"]
    B --> C["Multi-Scale Feature Extraction"]
    C --> D["Feature Projection"]
    D --> E["PANet-Style Feature Aggregation"]
    E --> F["YOLOv12 Detection Head"]
    F --> G["Bounding Boxes and ICDAS Classes"]
```

### ICDAS Categories

The detection model contains seven classes:

| Class | Category |
|:---:|:---|
| D0 | ICDAS 0 |
| D1 | ICDAS 1 |
| D2 | ICDAS 2 |
| D3 | ICDAS 3 |
| D4 | ICDAS 4 |
| D5 | ICDAS 5 |
| D6 | ICDAS 6 |

Model configuration:

`configs/models/yolov12n_efficientnetb0_panet.yaml`

## Dataset and Experimental Design

Four dataset configurations are used to investigate the effects of dataset composition and preprocessing.

| Configuration | Description |
|:---|:---|
| C0 | Original baseline dataset |
| C1 | C0 combined with 532 additional training images |
| C2 | C1 with offline data augmentation |
| C3 | C2 with CLAHE image enhancement |

### C1 Dataset Integration

The additional 532 images were selected from the ICDAS_1889 dataset based on the presence of at least one D1 or D2 annotation.

All annotations in the selected images were retained. The additional images were incorporated into the training split only.

C1 dataset distribution:

| Split | Images |
|:---|---:|
| Training | 3,760 |
| Validation | 939 |
| Testing | 450 |
| **Total** | **5,149** |

The validation and test splits remain unchanged from the baseline dataset.

### Dataset Source

The merged C1 dataset is available through Roboflow:

[Dental Caries ICDAS Merged - C1](https://app.roboflow.com/gabe-simanjuntak/dental-caries-icdas-merged-c1-etuqu/1)

Dataset files are not included in this repository. Access, licensing, and image redistribution permissions must be respected when reproducing the experiments.

## Research Pipeline

```mermaid
flowchart TD
    A["Baseline Dataset C0"] --> B["Additional Data Integration"]
    B --> C["C1 Dataset"]
    C --> D["Offline Augmentation"]
    D --> E["C2 Dataset"]
    E --> F["CLAHE Enhancement"]
    F --> G["C3 Dataset"]
    G --> H["Model Training"]
    H --> I["Detection and Ordinal Evaluation"]
    I --> J["Structured Pruning"]
    J --> K["Fine-Tuning"]
    K --> L["ONNX Export and Quantization"]
    L --> M["Mobile Benchmark Evaluation"]
```

## Dataset Preparation

Dataset preparation scripts:

| Process | Script |
|:---|:---|
| Baseline and additional data preparation | `scripts/build_c0_c1.py` |
| Offline augmentation | `scripts/build_c2.py` |
| CLAHE enhancement | `scripts/build_c3.py` |

The preparation pipeline expects local dataset files under:

`datasets/experiments/`

The C2 preparation script uses C1 as its source, while C3 uses C2.

## Model Training

Training scripts are organized according to the dataset configuration.

| Configuration | Script |
|:---|:---|
| C0 | `scripts/train_final.py` |
| C1 | `scripts/train_c1.py` |
| C2 | `scripts/train_c2.py` |
| C3 | `scripts/train_c3.py` |

The main training configuration uses:

| Parameter | Value |
|:---|:---|
| Epochs | 100 |
| Batch size | 8 |
| Image size | 640 |
| Patience | 20 |
| Optimizer | AdamW |
| Device | CUDA GPU |

### Revision Multi-Seed Experiments

The revision multi-seed training script supports C0 and C2, with seeds 123 and 456, and two augmentation settings.

Script:

`scripts/train_revision_multiseed.py`

Example:

```bash
python scripts/train_revision_multiseed.py --config C0 --seed 123 --augmentation none
```

Available arguments:

- `--config`: C0 or C2
- `--seed`: 123 or 456
- `--augmentation`: none or yolo

## Model Evaluation

The evaluation pipeline includes detection metrics and ordinal ICDAS evaluation.

| Evaluation | Script |
|:---|:---|
| Validation comparison | `scripts/evaluate_bab4_all.py` |
| Ordinal ICDAS evaluation | `scripts/evaluate_ordinal_final_training.py` |
| Final test of pruned models | `scripts/evaluate_final_test_c0_pruning.py` |
| ONNX model evaluation | `scripts/evaluate_c0_onnx_conf025_iou050.py` |

### Evaluation Metrics

Detection evaluation includes:

- Precision
- Recall
- F1-score
- Mean Average Precision (mAP)

Ordinal evaluation is included to analyze model performance across ICDAS severity levels.

Actual experimental results and summary tables should be added to `results/summaries/` when prepared for publication.

## Model Compression and Optimization

The compression pipeline investigates structured pruning and quantization for reducing model complexity and supporting mobile deployment.

| Process | Script |
|:---|:---|
| Structured pruning | `scripts/prune_c0_panet.py` |
| Fine-tuning pruned models | `scripts/finetune_c0_panet_pruned.py` |
| ONNX export | `scripts/export_c0_onnx_finetuned_corrected.py` |
| INT8 quantization | `scripts/quantize_c0_int8_finetuned_corrected.py` |

The implemented pipeline includes:

1. Structured pruning of selected model components.
2. Fine-tuning of pruned checkpoints.
3. Export to ONNX format.
4. INT8 quantization using ONNX Runtime tools.

## Mobile Deployment

Optimized ONNX models are evaluated through a separate Flutter-based Android benchmarking application.

The mobile benchmark repository contains:

- Flutter inference interface.
- Kotlin native Android integration.
- OpenCV image preprocessing.
- ONNX Runtime model execution.
- FP32, FP16, and INT8 model variants.
- Single-image and batch evaluation.

Related repository:

**[Dental Caries Mobile Benchmark](https://github.com/GabeSimanjuntak/dental-caries-mobile-benchmark)**

## Project Structure

```text
dental-caries-icdas-yolov12/
├── configs/
│   └── models/
│       └── yolov12n_efficientnetb0_panet.yaml
├── scripts/
│   ├── build_c0_c1.py
│   ├── build_c2.py
│   ├── build_c3.py
│   ├── train_*.py
│   ├── evaluate_*.py
│   ├── prune_c0_panet.py
│   ├── finetune_c0_panet_pruned.py
│   ├── export_c0_onnx_finetuned_corrected.py
│   └── quantize_c0_int8_finetuned_corrected.py
├── docs/
├── results/
│   └── summaries/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### Requirements

- Python environment compatible with the installed dependencies.
- NVIDIA GPU and compatible CUDA environment for the training pipeline.
- Dataset files configured at the expected local paths.

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install PyTorch and TorchVision separately using versions compatible with the target CUDA environment.

Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

### Tested Environment

| Package | Version |
|:---|:---|
| PyTorch | 2.14.0+cu126 |
| TorchVision | 0.29.0+cu126 |
| Ultralytics | 8.4.199 |
| NumPy | 2.5.4 |
| OpenCV | 5.0.0.93 |
| PyYAML | 6.0.3 |
| Torch-Pruning | 1.6.1 |
| ONNX | 1.23.2 |
| ONNX Runtime | 1.32.0 |

## Reproducibility

- Training scripts define experiment configurations and random seeds.
- Dataset splits are maintained separately for training, validation, and testing.
- Dataset files and trained checkpoints are not included in the repository.
- Local dataset paths may need adjustment before running the scripts.
- Long-running training should be executed in a persistent terminal session such as `tmux`.

## Repository Scope

This repository contains selected source code and configurations for the dental caries detection research.

Large datasets, training checkpoints, generated model files, and temporary experiment outputs are maintained separately.

## Disclaimer

This repository is intended for academic research and experimentation. The model is not a clinically validated dental diagnostic system.

---

<div align="center">

**YOLOv12 | EfficientNet-B0 | ICDAS | Dental Caries Detection**

</div>
