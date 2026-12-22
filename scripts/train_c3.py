
from pathlib import Path
import torch
import random
import numpy as np
from ultralytics import YOLO

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_YAML = ROOT / "configs/models/yolov12n_efficientnetb0_panet.yaml"
DATA_YAML = ROOT / "datasets/experiments/C3/data.yaml"

SEED = 42

# Training configuration
BATCH_SIZE = 8
IMAGE_SIZE = 640
EPOCHS = 100
PATIENCE = 20

# Best hyperparameters from Optuna Trial 0
LR0 = 0.0013292918943162175
LRF = 0.1667521176194013
WEIGHT_DECAY = 0.000291063591313307

BOX = 17.97652347344814
CLS = 0.4872223685309238
DFL = 1.0459808211767092

OUTPUT_DIR = ROOT / "runs/final_training"

# ==========================================
# REPRODUCIBILITY
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA tidak tersedia!")

if not MODEL_YAML.exists():
    raise FileNotFoundError(MODEL_YAML)

if not DATA_YAML.exists():
    raise FileNotFoundError(DATA_YAML)

# ==========================================
# INFORMATION
# ==========================================

print("=" * 65)
print("FINAL TRAINING - DENTAL CARIES DETECTION")
print("=" * 65)

print("GPU:", torch.cuda.get_device_name(0))
print("Model:", MODEL_YAML.name)
print("Dataset: C0")
print("Epochs:", EPOCHS)
print("Patience:", PATIENCE)
print("Batch:", BATCH_SIZE)
print("Image size:", IMAGE_SIZE)
print("Optimizer: AdamW")
print("AMP: True")

# ==========================================
# LOAD MODEL
# ==========================================

torch.cuda.empty_cache()

print("\n[1] Loading model...")

model = YOLO(str(MODEL_YAML), task="detect")

# ==========================================
# TRAINING
# ==========================================

print("\n[2] Starting final training...")

results = model.train(
    data=str(DATA_YAML),

    epochs=EPOCHS,
    patience=PATIENCE,

    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,

    device=0,
    workers=0,
    cache="disk",

    optimizer="AdamW",

    lr0=LR0,
    lrf=LRF,
    weight_decay=WEIGHT_DECAY,

    box=BOX,
    cls=CLS,
    dfl=DFL,

    momentum=0.937,
    warmup_epochs=3.0,
    warmup_momentum=0.8,
    warmup_bias_lr=0.1,

    pretrained=False,
    amp=True,

    seed=SEED,
    deterministic=True,

    close_mosaic=10,

    project=str(OUTPUT_DIR),
    name="c3_final",
    exist_ok=False,

    save=True,
    save_period=10,
    plots=True,
    val=True,
    verbose=True,
)

# ==========================================
# RESULTS
# ==========================================

torch.cuda.synchronize()

print("\n" + "=" * 65)
print("FINAL TRAINING FINISHED")
print("=" * 65)

print("Best weights:",
      OUTPUT_DIR / "c0_final" / "weights" / "best.pt")

print("Last weights:",
      OUTPUT_DIR / "c0_final" / "weights" / "last.pt")

print("Results:",
      OUTPUT_DIR / "c0_final" / "results.csv")

print("Training step: SUCCESS")
