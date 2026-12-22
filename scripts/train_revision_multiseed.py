from pathlib import Path
import argparse
import random
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

MODEL = ROOT / "configs/models/yolov12n_efficientnetb0_panet.yaml"

DATASETS = {
    "C0": ROOT / "datasets/experiments/C0/data.yaml",
    "C2": ROOT / "datasets/experiments/C2/data.yaml",
}

BASE = {
    "epochs": 100,
    "patience": 20,
    "batch": 8,
    "imgsz": 640,
    "device": 0,
    "workers": 0,
    "cache": "disk",
    "optimizer": "AdamW",
    "lr0": 0.0013292918943162175,
    "lrf": 0.1667521176194013,
    "weight_decay": 0.000291063591313307,
    "momentum": 0.937,
    "warmup_epochs": 3.0,
    "warmup_momentum": 0.8,
    "warmup_bias_lr": 0.1,
    "box": 17.97652347344814,
    "cls": 0.4872223685309238,
    "dfl": 1.0459808211767092,
    "pretrained": False,
    "amp": True,
    "deterministic": True,
    "save": True,
    "save_period": 10,
    "plots": True,
    "val": True,
    "verbose": True,
}

NO_ONLINE_AUG = {
    "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0,
    "degrees": 0.0, "translate": 0.0, "scale": 0.0,
    "shear": 0.0, "perspective": 0.0,
    "flipud": 0.0, "fliplr": 0.0,
    "bgr": 0.0, "mosaic": 0.0, "mixup": 0.0,
    "cutmix": 0.0, "copy_paste": 0.0,
    "close_mosaic": 0,
}

YOLO_ONLINE_AUG = {
    "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4,
    "degrees": 0.0, "translate": 0.1, "scale": 0.5,
    "shear": 0.0, "perspective": 0.0,
    "flipud": 0.0, "fliplr": 0.5,
    "bgr": 0.0, "mosaic": 1.0, "mixup": 0.0,
    "cutmix": 0.0, "copy_paste": 0.0,
    "close_mosaic": 10,
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=["C0", "C2"], required=True)
    parser.add_argument("--seed", type=int, choices=[123, 456], required=True)
    parser.add_argument(
        "--augmentation",
        choices=["none", "yolo"],
        required=True
    )
    args = parser.parse_args()

    config = args.config
    seed = args.seed
    aug = args.augmentation

    data = DATASETS[config]
    project = ROOT / "runs/revision_training" / (
        "no_online_aug" if aug == "none" else "c0_online_aug"
    )
    name = f"{config}_seed{seed}"
    output = project / name

    if output.exists():
        raise FileExistsError(f"Output sudah ada: {output}")

    if not MODEL.is_file() or not data.is_file():
        raise FileNotFoundError("Model YAML atau dataset YAML tidak ditemukan.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA tidak tersedia. Training dibatalkan.")

    print("=" * 65)
    print("REVISION MULTI-SEED TRAINING")
    print("Config:", config)
    print("Seed:", seed)
    print("Online augmentation:", aug)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Output:", output)
    print("=" * 65)

    torch.cuda.empty_cache()
    model = YOLO(str(MODEL), task="detect")

    augmentation = NO_ONLINE_AUG if aug == "none" else YOLO_ONLINE_AUG

    model.train(
        data=str(data),
        **BASE,
        **augmentation,
        seed=seed,
        project=str(project),
        name=name,
        exist_ok=False,
        resume=False,
    )

    print("TRAINING SELESAI:", output)

if __name__ == "__main__":
    main()
