from pathlib import Path
import json
import random

import cv2
import numpy as np
import onnx

from ultralytics.data.augment import LetterBox
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    CalibrationMethod,
    quantize_static,
)

ROOT = Path.home() / "TA_Dental_Caries"
MODEL_ROOT = ROOT / "runs/compression/c0_onnx_finetuned_corrected"
TRAIN_DIR = ROOT / "datasets/experiments/C0/train/images"

IMAGE_SIZE = 640
CALIBRATION_SAMPLES = 200
RANDOM_SEED = 42

MODELS = [
    "C0_Baseline",
    "C0_Pruning10",
    "C0_Pruning20",
    "C0_Pruning30",
]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


class C0CalibrationReader(CalibrationDataReader):
    def __init__(self, image_paths, input_name):
        self.image_paths = image_paths
        self.input_name = input_name
        self.index = 0

        self.letterbox = LetterBox(
            new_shape=(IMAGE_SIZE, IMAGE_SIZE),
            auto=False,
            scale_fill=False,
            scaleup=True,
            stride=32,
        )

    def get_next(self):
        if self.index >= len(self.image_paths):
            return None

        path = self.image_paths[self.index]
        self.index += 1

        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(f"Gagal membaca gambar: {path}")

        image = self.letterbox(image=image)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.transpose(2, 0, 1)
        image = np.ascontiguousarray(
            image, dtype=np.float32
        ) / 255.0

        return {self.input_name: image[None, ...]}

    def rewind(self):
        self.index = 0


def main():
    if not TRAIN_DIR.is_dir():
        raise FileNotFoundError(TRAIN_DIR)

    images = sorted(
        p for p in TRAIN_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    if len(images) < CALIBRATION_SAMPLES:
        raise RuntimeError(
            f"Gambar tidak cukup: {len(images)}"
        )

    rng = random.Random(RANDOM_SEED)

    calibration_images = sorted(
        rng.sample(images, CALIBRATION_SAMPLES)
    )

    manifest = (
        MODEL_ROOT / "calibration_images_seed42.txt"
    )

    manifest.write_text(
        "\n".join(str(p) for p in calibration_images) + "\n"
    )

    print("=" * 65)
    print("C0 INT8 STATIC QUANTIZATION")
    print("=" * 65)
    print("Training images:", len(images))
    print("Calibration images:", len(calibration_images))
    print("Random seed:", RANDOM_SEED)
    print("Calibration manifest:", manifest)

    summary = []

    for name in MODELS:
        folder = MODEL_ROOT / name

        fp32_path = folder / "model_fp32.onnx"
        int8_path = folder / "model_int8_qdq.onnx"

        info_path = folder / "int8_calibration_info.json"

        if not fp32_path.is_file():
            raise FileNotFoundError(fp32_path)

        model = onnx.load(str(fp32_path))
        onnx.checker.check_model(model)

        input_name = model.graph.input[0].name

        conv_nodes = [
            node.name
            for node in model.graph.node
            if node.op_type == "Conv"
        ]

        reader = C0CalibrationReader(
            calibration_images,
            input_name,
        )

        print("\n" + "=" * 65)
        print("Quantizing:", name)
        print("Conv nodes:", len(conv_nodes))

        quantize_static(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QUInt8,
            calibrate_method=CalibrationMethod.MinMax,
            op_types_to_quantize=["Conv"],
            extra_options={
                "WeightSymmetric": True,
                "ActivationSymmetric": False,
            },
        )

        quantized_model = onnx.load(str(int8_path))
        onnx.checker.check_model(quantized_model)

        fp32_size = fp32_path.stat().st_size / 1024**2
        int8_size = int8_path.stat().st_size / 1024**2

        result = {
            "model": name,
            "source_model": str(fp32_path),
            "output_model": str(int8_path),
            "calibration_dataset": str(TRAIN_DIR),
            "total_training_images": len(images),
            "calibration_samples": len(calibration_images),
            "random_seed": RANDOM_SEED,
            "image_size": IMAGE_SIZE,
            "method": "MinMax",
            "format": "QDQ",
            "weight_type": "QInt8",
            "activation_type": "QUInt8",
            "per_channel": True,
            "quantized_op_types": ["Conv"],
            "conv_nodes": len(conv_nodes),
            "fp32_size_mb": round(fp32_size, 4),
            "int8_size_mb": round(int8_size, 4),
            "reduction_percent": round(
                (1 - int8_size / fp32_size) * 100, 2
            ),
        }

        info_path.write_text(
            json.dumps(result, indent=4)
        )

        summary.append(result)

        print(f"FP32 size: {fp32_size:.2f} MB")
        print(f"INT8 size: {int8_size:.2f} MB")
        print(
            f"Reduction: {result['reduction_percent']:.2f}%"
        )
        print("ONNX checker: PASSED")

    summary_path = MODEL_ROOT / "int8_summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=4)
    )

    print("\n" + "=" * 65)
    print("ALL C0 INT8 QUANTIZATION COMPLETED")
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
