
from pathlib import Path
import csv

import torch
import torch.nn as nn
import yaml

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer


# ============================================================
# CONFIGURATION
# ============================================================

DATASET = "datasets/experiments/C0/data.yaml"

PRUNED_DIR = Path("runs/compression/c0_panet_pruned")
OUTPUT_DIR = Path("runs/compression/c0_panet_pruned_finetuned_corrected").resolve()

PRUNING_RATIOS = (10, 20, 30)

EPOCHS = 100
PATIENCE = 20

BATCH = 8
IMAGE_SIZE = 640
DEVICE = 0
WORKERS = 0

SEED = 42

LR0 = 0.0013292918943162175
LRF = 0.1667521176194013
WEIGHT_DECAY = 0.000291063591313307
WARMUP_EPOCHS = 3

OPTIMIZER = "AdamW"

BOX = 17.97652347344814
CLS = 0.4872223685309238
DFL = 1.0459808211767092

MOMENTUM = 0.937
WARMUP_MOMENTUM = 0.8
WARMUP_BIAS_LR = 0.1

BASELINE_PARAMS = 5_286_369
NUM_CLASSES = 7

PANET_PREFIXES = (
    "model.9.",
    "model.12.",
    "model.15.",
)


# ============================================================
# CUSTOM TRAINER
# ============================================================

class PrunedDetectionTrainer(DetectionTrainer):

    def get_model(self, cfg=None, weights=None, verbose=True):

        if weights is not None:
            print("\n" + "=" * 65)
            print("[PRUNING] PRESERVING PRUNED MODEL")
            print("=" * 65)

            model = self.set_model_names_for_load(weights)

            print("[PRUNING] Existing model architecture will be reused.")

            return model

        raise RuntimeError(
            "[PRUNING ERROR] Checkpoint pruned tidak diteruskan "
            "ke custom trainer. Training dibatalkan."
        )


# ============================================================
# MODEL AUDIT
# ============================================================

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def get_panet_signature(model):

    signature = {}

    for name, module in model.named_modules():

        if not isinstance(module, nn.Conv2d):
            continue

        if not name.startswith(PANET_PREFIXES):
            continue

        signature[name] = {
            "in_channels": module.in_channels,
            "out_channels": module.out_channels,
            "kernel_size": tuple(module.kernel_size),
        }

    return signature


def audit_model(model, label):

    params = count_parameters(model)
    signature = get_panet_signature(model)

    print("\n" + "=" * 65)
    print("MODEL AUDIT:", label)
    print("=" * 65)

    print("Parameters:", f"{params:,}")
    print("PANet Conv2d layers:", len(signature))

    for name, values in signature.items():
        print(
            f"{name}: "
            f"in={values['in_channels']}, "
            f"out={values['out_channels']}"
        )

    return {
        "parameters": params,
        "signature": signature,
    }


def audit_checkpoint(path, label, expected_signature):

    if not path.exists():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {path}")

    model = YOLO(str(path))

    result = audit_model(model.model, label)

    if result["parameters"] >= BASELINE_PARAMS:
        raise RuntimeError(
            f"{label}: parameter kembali ke baseline."
        )

    if result["signature"] != expected_signature:
        raise RuntimeError(
            f"{label}: struktur channel PANet berubah."
        )

    if model.model.nc != NUM_CLASSES:
        raise RuntimeError(
            f"{label}: jumlah kelas bukan {NUM_CLASSES}."
        )

    print(f"{label}: AUDIT SUCCESS")

    return result


# ============================================================
# ENVIRONMENT
# ============================================================

def check_environment():

    print("=" * 65)
    print("ENVIRONMENT CHECK")
    print("=" * 65)

    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA tidak tersedia. Fine-tuning dihentikan."
        )

    print("GPU:", torch.cuda.get_device_name(DEVICE))

    if not Path(DATASET).exists():
        raise FileNotFoundError(
            f"Dataset C0 tidak ditemukan: {DATASET}"
        )


# ============================================================
# TRAIN ONE MODEL
# ============================================================

def train_one(ratio):

    print("\n" + "=" * 75)
    print(f"C0 PANET PRUNED FINE-TUNING {ratio}%")
    print("=" * 75)

    checkpoint = (
        PRUNED_DIR / f"C0_PANET_PRUNED_{ratio}.pt"
    )

    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint pruning tidak ditemukan: {checkpoint}"
        )

    run_name = f"c0_panet_pruned_{ratio}"

    print("Checkpoint:", checkpoint)
    print("Dataset:", DATASET)
    print("Output:", OUTPUT_DIR / run_name)
    print("Epochs:", EPOCHS)
    print("Patience:", PATIENCE)

    # Load pruned model
    model = YOLO(str(checkpoint))

    before = audit_model(
        model.model,
        f"BEFORE FINE-TUNING {ratio}%",
    )

    if before["parameters"] >= BASELINE_PARAMS:
        raise RuntimeError(
            "Checkpoint bukan model yang lebih kecil dari baseline."
        )

    if not before["signature"]:
        raise RuntimeError(
            "Tidak ditemukan Conv2d PANet untuk diaudit."
        )

    if model.model.nc != NUM_CLASSES:
        raise RuntimeError(
            f"Jumlah kelas awal salah: {model.model.nc}"
        )

    # Fine-tuning
    results = model.train(

        trainer=PrunedDetectionTrainer,

        data=DATASET,

        epochs=EPOCHS,
        patience=PATIENCE,

        batch=BATCH,
        imgsz=IMAGE_SIZE,

        device=DEVICE,
        workers=WORKERS,

        project=str(OUTPUT_DIR),
        name=run_name,

        # Avoid accidentally overwriting previous runs.
        exist_ok=False,

        pretrained=True,

        optimizer=OPTIMIZER,

        lr0=LR0,
        lrf=LRF,
        weight_decay=WEIGHT_DECAY,

        box=BOX,
        cls=CLS,
        dfl=DFL,

        momentum=MOMENTUM,
        warmup_epochs=WARMUP_EPOCHS,
        warmup_momentum=WARMUP_MOMENTUM,
        warmup_bias_lr=WARMUP_BIAS_LR,

        seed=SEED,
        deterministic=True,

        amp=True,
        cache="disk",

        val=True,
        split="val",

        save=True,
        save_period=10,
        plots=True,

        # Same augmentation configuration as previous C3 experiment.
        cos_lr=False,
        close_mosaic=10,

        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,

        degrees=0.0,
        translate=0.1,
        scale=0.5,

        shear=0.0,
        perspective=0.0,

        flipud=0.0,
        fliplr=0.5,

        mosaic=1.0,
        mixup=0.0,
        cutmix=0.0,

        auto_augment="randaugment",
        erasing=0.4,

        resume=False,
    )

    print("\nFine-tuning completed:", ratio)

    # Output files
    save_dir = Path(results.save_dir)

    best_checkpoint = save_dir / "weights" / "best.pt"
    last_checkpoint = save_dir / "weights" / "last.pt"
    results_csv = save_dir / "results.csv"
    args_yaml = save_dir / "args.yaml"

    for path in (
        best_checkpoint,
        last_checkpoint,
        results_csv,
        args_yaml,
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"File hasil training tidak ditemukan: {path}"
            )

    print("Best checkpoint:", best_checkpoint)
    print("Last checkpoint:", last_checkpoint)
    print("Results CSV:", results_csv)

    # Audit best.pt
    best_audit = audit_checkpoint(
        best_checkpoint,
        f"BEST CHECKPOINT {ratio}%",
        before["signature"],
    )

    # Audit last.pt
    last_audit = audit_checkpoint(
        last_checkpoint,
        f"LAST CHECKPOINT {ratio}%",
        before["signature"],
    )

    # Read actual epochs
    with open(results_csv, newline="") as file:
        rows = list(csv.DictReader(file))

    actual_epochs = len(rows)

    print("Actual epochs:", actual_epochs)

    # Read saved training arguments
    with open(args_yaml) as file:
        saved_args = yaml.safe_load(file)

    print("Dataset recorded:", saved_args.get("data"))
    print("Epoch target recorded:", saved_args.get("epochs"))

    if str(saved_args.get("data")) != DATASET:
        raise RuntimeError(
            "Dataset dalam args.yaml tidak sesuai dengan C0."
        )

    print("\n" + "=" * 65)
    print(f"AUDIT SUCCESS: C0 PRUNED {ratio}%")
    print("=" * 65)

    print("Parameters before:", f"{before['parameters']:,}")
    print("Best parameters:", f"{best_audit['parameters']:,}")
    print("Last parameters:", f"{last_audit['parameters']:,}")
    print("Baseline parameters:", f"{BASELINE_PARAMS:,}")
    print("Actual epochs:", actual_epochs)
    print("PANet structure: PRESERVED")
    print("Number of classes:", NUM_CLASSES)

    return {
        "pruning_ratio": ratio,
        "parameters_before": before["parameters"],
        "best_parameters_after": best_audit["parameters"],
        "last_parameters_after": last_audit["parameters"],
        "actual_epochs": actual_epochs,
        "panet_structure_preserved": True,
        "save_dir": str(save_dir),
        "best_checkpoint": str(best_checkpoint),
        "last_checkpoint": str(last_checkpoint),
        "results_csv": str(results_csv),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    torch.manual_seed(SEED)

    check_environment()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    for ratio in PRUNING_RATIOS:
        result = train_one(ratio)
        results.append(result)

    # Save summary
    summary_path = OUTPUT_DIR / "finetuning_summary.csv"

    fieldnames = [
        "pruning_ratio",
        "parameters_before",
        "best_parameters_after",
        "last_parameters_after",
        "actual_epochs",
        "panet_structure_preserved",
        "save_dir",
        "best_checkpoint",
        "last_checkpoint",
        "results_csv",
    ]

    with open(summary_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 75)
    print("ALL C0 PRUNED MODELS FINE-TUNING COMPLETED")
    print("=" * 75)

    for result in results:
        print("\nPruning:", result["pruning_ratio"], "%")
        print(
            "Parameters:",
            f"{result['parameters_before']:,}",
            "->",
            f"{result['best_parameters_after']:,}",
        )
        print("Actual epochs:", result["actual_epochs"])
        print("Best:", result["best_checkpoint"])

    print("\nSummary:", summary_path)


if __name__ == "__main__":
    main()
