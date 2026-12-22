from pathlib import Path
import json
import shutil
import torch
import onnx
from ultralytics import YOLO

ROOT = Path.home() / "TA_Dental_Caries"
OUTPUT_DIR = ROOT / "runs/compression/c0_onnx_finetuned_corrected"

MODELS = {
    "C0_Baseline": (
        ROOT / "runs/final_training/c0_final/weights/best.pt"
    ),
    "C0_Pruning10": (
        ROOT / "runs/compression/c0_panet_pruned_finetuned_corrected/"
        "c0_panet_pruned_10/weights/best.pt"
    ),
    "C0_Pruning20": (
        ROOT / "runs/compression/c0_panet_pruned_finetuned_corrected/"
        "c0_panet_pruned_20/weights/best.pt"
    ),
    "C0_Pruning30": (
        ROOT / "runs/compression/c0_panet_pruned_finetuned_corrected/"
        "c0_panet_pruned_30/weights/best.pt"
    ),
}

IMAGE_SIZE = 640


def export_model(name, checkpoint, half=False):
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    output_folder = OUTPUT_DIR / name
    output_folder.mkdir(parents=True, exist_ok=True)

    fmt = "FP16" if half else "FP32"
    target = output_folder / f"model_{fmt.lower()}.onnx"

    print("\n" + "=" * 65)
    print(f"MODEL: {name} | FORMAT: {fmt}")
    print("Checkpoint:", checkpoint)

    model = YOLO(str(checkpoint))

    exported = model.export(
        format="onnx",
        imgsz=IMAGE_SIZE,
        batch=1,
        half=half,
        dynamic=False,
        simplify=True,
        device=0 if half else "cpu",
    )

    exported = Path(exported)

    if not exported.is_file():
        raise FileNotFoundError(exported)

    if target.exists():
        target.unlink()

    shutil.move(str(exported), str(target))

    onnx_model = onnx.load(str(target))
    onnx.checker.check_model(onnx_model)

    size_mb = target.stat().st_size / (1024 ** 2)

    print("ONNX:", target)
    print(f"Size: {size_mb:.2f} MB")
    print("ONNX checker: PASSED")

    return {
        "model": name,
        "format": fmt,
        "checkpoint": str(checkpoint),
        "onnx_path": str(target),
        "size_mb": round(size_mb, 4),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    results = []

    for name, checkpoint in MODELS.items():
        results.append(export_model(name, checkpoint, half=False))

        if torch.cuda.is_available():
            results.append(export_model(name, checkpoint, half=True))
        else:
            print(f"Skipping FP16 for {name}: CUDA unavailable")

    summary_path = OUTPUT_DIR / "export_summary.json"
    summary_path.write_text(json.dumps(results, indent=4))

    print("\n" + "=" * 65)
    print("EXPORT COMPLETED")
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
