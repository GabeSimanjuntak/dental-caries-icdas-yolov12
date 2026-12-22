
import csv
from pathlib import Path

import torch
import torch.nn as nn
import torch_pruning as tp
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = Path(
    "runs/final_training/c0_final/weights/best.pt"
)

IMAGE_SIZE = 640
PRUNING_RATIOS = (0.10, 0.20, 0.30)

PANET_PREFIXES = (
    "model.9.",
    "model.12.",
    "model.15.",
)

OUTPUT_DIR = Path("runs/compression/c0_panet_pruned")
DEVICE = "cpu"

BASELINE_PARAMS = 5_286_369
NUM_CLASSES = 7


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def count_params(model):
    return sum(p.numel() for p in model.parameters())


def get_panet_channels(model):
    return {
        name: module.out_channels
        for name, module in model.named_modules()
        if isinstance(module, nn.Conv2d)
        and name.startswith(PANET_PREFIXES)
    }


def get_detect_channels(model):
    return {
        name: module.out_channels
        for name, module in model.named_modules()
        if isinstance(module, nn.Conv2d)
        and name.startswith("model.19.")
    }


def validate_forward(model):
    model.eval()

    example = torch.randn(
        1, 3, IMAGE_SIZE, IMAGE_SIZE,
        device=next(model.parameters()).device,
    )

    with torch.no_grad():
        output = model(example)

    print("Output shape:", tuple(output[0].shape))
    print("Class count:", len(model.names))

    assert len(model.names) == NUM_CLASSES, (
        "Jumlah kelas ICDAS berubah!"
    )

    assert output[0].shape[1] == 11, (
        "Output detection tidak sesuai ekspektasi!"
    )

    return True


# ============================================================
# DEBUG IMPORTANCE
# ============================================================

class DebugMagnitudeImportance:

    def __init__(self, model):
        self.base = tp.importance.MagnitudeImportance(p=1)

        self.module_names = {
            id(module): name
            for name, module in model.named_modules()
        }

    def __call__(self, group):
        try:
            return self.base(group)

        except IndexError:
            print("\nINDEX ERROR INSIDE MAGNITUDE IMPORTANCE")

            for dep, idxs in group:
                module = getattr(
                    dep.target,
                    "module",
                    None,
                )

                name = self.module_names.get(
                    id(module),
                    "UNKNOWN_MODULE",
                )

                print("\nLayer:", name)
                print("Handler:", dep.handler)

                if module is not None and hasattr(module, "weight"):
                    print("Weight shape:", tuple(module.weight.shape))
                    print("Indices:", [int(i) for i in idxs])

            raise


# ============================================================
# PRUNING EXPERIMENT
# ============================================================

def run_pruning(ratio):

    print("\n" + "=" * 70)
    print(f"C0 PANET STRUCTURED PRUNING: {ratio:.0%}")
    print("=" * 70)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint C0 tidak ditemukan: {MODEL_PATH}"
        )

    yolo = YOLO(str(MODEL_PATH))
    model = yolo.model.to(DEVICE).eval()

    for parameter in model.parameters():
        parameter.requires_grad_(True)

    params_before = count_params(model)

    if params_before != BASELINE_PARAMS:
        raise RuntimeError(
            f"Baseline parameter tidak sesuai: {params_before:,}"
        )

    panet_before = get_panet_channels(model)
    detect_before = get_detect_channels(model)

    print("Checkpoint:", MODEL_PATH)
    print("Parameters before:", f"{params_before:,}")
    print("PANet Conv candidates:", len(panet_before))
    print("Detect Conv layers:", len(detect_before))

    if not panet_before:
        raise RuntimeError("Tidak ditemukan layer PANet.")

    candidates = [
        module
        for name, module in model.named_modules()
        if isinstance(module, nn.Conv2d)
        and name.startswith(PANET_PREFIXES)
    ]

    candidate_ids = {id(module) for module in candidates}

    ignored = [
        module
        for module in model.modules()
        if isinstance(module, nn.Conv2d)
        and id(module) not in candidate_ids
    ]

    print("Ignored Conv2d layers:", len(ignored))

    importance = DebugMagnitudeImportance(model)

    print("\nInitializing MetaPruner...")

    pruner = tp.pruner.MetaPruner(
        model,
        example_inputs=torch.randn(
            1, 3, IMAGE_SIZE, IMAGE_SIZE,
            device=DEVICE,
        ),
        importance=importance,
        global_pruning=True,
        pruning_ratio=ratio,
        ignored_layers=ignored,
        root_module_types=[nn.Conv2d],
        iterative_steps=1,
        round_to=8,
    )

    print("Applying structured pruning...")
    pruner.step()

    model.eval()

    params_after = count_params(model)
    panet_after = get_panet_channels(model)
    detect_after = get_detect_channels(model)

    reduction = (
        (params_before - params_after) / params_before
    ) * 100

    print("\nParameters before:", f"{params_before:,}")
    print("Parameters after :", f"{params_after:,}")
    print("Parameters removed:", f"{params_before - params_after:,}")
    print(f"Actual parameter reduction: {reduction:.4f}%")

    if params_after >= params_before:
        raise RuntimeError(
            "Pruning tidak mengurangi jumlah parameter."
        )

    # PANet channel audit
    changed = 0

    print("\nPANet channel changes:")

    for name, before in panet_before.items():
        after = panet_after.get(name)

        if after is None:
            raise RuntimeError(f"PANet layer hilang: {name}")

        if before != after:
            changed += 1
            print(f"{name}: {before} -> {after}")

    print(f"Changed PANet layers: {changed}/{len(panet_before)}")

    if changed == 0:
        raise RuntimeError("Tidak ada channel PANet yang berubah.")

    # Detect audit
    detect_unchanged = detect_before == detect_after

    print("Detect output channels unchanged:", detect_unchanged)

    if not detect_unchanged:
        raise RuntimeError("Layer Detect ikut berubah!")

    # Forward validation
    validate_forward(model)

    # Save checkpoint
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ratio_percent = int(ratio * 100)

    checkpoint_path = (
        OUTPUT_DIR / f"C0_PANET_PRUNED_{ratio_percent}.pt"
    )

    yolo.save(str(checkpoint_path))

    # Reload saved checkpoint to verify serialization
    saved_model = YOLO(str(checkpoint_path)).model
    saved_params = count_params(saved_model)

    if saved_params != params_after:
        raise RuntimeError(
            "Parameter checkpoint setelah reload tidak sama "
            "dengan model hasil pruning."
        )

    validate_forward(saved_model)

    checkpoint_size = (
        checkpoint_path.stat().st_size / (1024 * 1024)
    )

    print("\nCheckpoint saved:", checkpoint_path)
    print(f"Checkpoint size: {checkpoint_size:.3f} MB")
    print("PRUNING VALIDATION: SUCCESS")

    return {
        "ratio": ratio,
        "params_before": params_before,
        "params_after": params_after,
        "parameters_removed": params_before - params_after,
        "parameter_reduction_percent": reduction,
        "panet_layers_changed": changed,
        "panet_layers_total": len(panet_before),
        "detect_unchanged": detect_unchanged,
        "checkpoint": str(checkpoint_path),
        "checkpoint_size_mb": checkpoint_size,
    }


# ============================================================
# SAVE SUMMARY
# ============================================================

def save_summary(results):

    summary_path = OUTPUT_DIR / "pruning_summary.csv"

    fieldnames = [
        "ratio",
        "params_before",
        "params_after",
        "parameters_removed",
        "parameter_reduction_percent",
        "panet_layers_changed",
        "panet_layers_total",
        "detect_unchanged",
        "checkpoint",
        "checkpoint_size_mb",
    ]

    with open(summary_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nSummary saved:", summary_path)


# ============================================================
# MAIN
# ============================================================

def main():

    torch.manual_seed(42)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for ratio in PRUNING_RATIOS:
        result = run_pruning(ratio)
        results.append(result)

    save_summary(results)

    print("\n" + "=" * 70)
    print("ALL C0 PANET PRUNING EXPERIMENTS COMPLETED")
    print("=" * 70)

    for result in results:
        print(
            f"\n{result['ratio']:.0%}: "
            f"{result['params_before']:,} -> "
            f"{result['params_after']:,}"
        )
        print("Checkpoint:", result["checkpoint"])


if __name__ == "__main__":
    main()
