from pathlib import Path
import json
import time

import cv2
import numpy as np
import torch
import pandas as pd
import onnxruntime as ort

from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops, nms

from evaluate_final_test_c0_pruning import (
    ROOT,
    CLASSES,
    IMAGE_SIZE,
    INFERENCE_CONF,
    ORDINAL_CONF,
    NMS_IOU,
    MATCH_IOU,
    MAX_DET,
    IOU_THRESHOLDS,
    load_gt,
    class_aware_correct,
    calculate_metrics,
)

import evaluate_final_test_c0_pruning as eval_metrics



# ============================================================
# CONFIGURATION
# ============================================================

ONNX_ROOT = ROOT / "runs/compression/c0_onnx_finetuned_corrected"

DATASET = ROOT / "datasets/experiments/C0"
IMAGE_DIR = DATASET / "test/images"
LABEL_DIR = DATASET / "test/labels"

OUTPUT = ROOT / "results/final_test_c0_onnx_conf025_iou050"

MODEL_NAMES = [
    "C0_Baseline",
    "C0_Pruning10",
    "C0_Pruning20",
    "C0_Pruning30",
]

FORMATS = [
    ("FP32", "model_fp32.onnx"),
    ("FP16", "model_fp16.onnx"),
    ("INT8", "model_int8_qdq.onnx"),
]


NUM_CLASSES = len(CLASSES)

# Confidence untuk mengumpulkan prediksi agar AP dapat dihitung
INFERENCE_CONF = 0.001

# Threshold operasional untuk Precision, Recall, F1, dan ordinal
ORDINAL_CONF = 0.25

NMS_IOU = 0.50
MATCH_IOU = 0.50

# Fungsi metrik menggunakan global constants dari modul asal.
eval_metrics.ORDINAL_CONF = ORDINAL_CONF
eval_metrics.MATCH_IOU = MATCH_IOU

EXPECTED_IMAGES = 450
WARMUP_RUNS = 5


# ============================================================
# GET TEST IMAGES
# ============================================================

def get_images():
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Test image directory not found: {IMAGE_DIR}"
        )

    images = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if len(images) != EXPECTED_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_IMAGES} test images, "
            f"got {len(images)}"
        )

    return images


# ============================================================
# PREPROCESSING
# ============================================================

def preprocess(image):
    original = image.copy()

    letterbox = LetterBox(
        new_shape=(IMAGE_SIZE, IMAGE_SIZE),
        auto=False,
        stride=32,
    )

    resized = letterbox(image=image)

    # BGR -> RGB
    # HWC -> CHW
    tensor = resized[:, :, ::-1].transpose(2, 0, 1)

    tensor = np.ascontiguousarray(
        tensor,
        dtype=np.float32,
    )

    # Normalize pixel values to 0-1
    tensor /= 255.0

    return tensor[None, ...], original


# ============================================================
# ONNX INFERENCE
# ============================================================

def run_inference(session, image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(
            f"Cannot read image: {image_path}"
        )

    input_tensor, original = preprocess(image)

    input_info = session.get_inputs()[0]

    input_name = input_info.name
    output_name = session.get_outputs()[0].name

    # Match input dtype to ONNX model
    if input_info.type == "tensor(float16)":
        input_tensor = input_tensor.astype(np.float16)

    elif input_info.type == "tensor(float)":
        input_tensor = input_tensor.astype(np.float32)

    else:
        raise TypeError(
            f"Unsupported ONNX input type: {input_info.type}"
        )

    # Run ONNX inference
    prediction = session.run(
        [output_name],
        {input_name: input_tensor},
    )[0]

    prediction = np.asarray(
        prediction,
        dtype=np.float32,
    )

    prediction = torch.from_numpy(
        np.ascontiguousarray(prediction)
    )

    if prediction.ndim != 3:
        raise RuntimeError(
            f"Unexpected output shape: {prediction.shape}"
        )

    # Handle output layout
    if prediction.shape[1] != 4 + NUM_CLASSES:

        if prediction.shape[2] == 4 + NUM_CLASSES:
            prediction = prediction.transpose(1, 2)

        else:
            raise RuntimeError(
                f"Expected {4 + NUM_CLASSES} output channels, "
                f"got {prediction.shape}"
            )

    # Non-Maximum Suppression
    detections = nms.non_max_suppression(
        prediction,
        conf_thres=INFERENCE_CONF,
        iou_thres=NMS_IOU,
        max_det=MAX_DET,
        nc=NUM_CLASSES,
        agnostic=False,
    )[0]

    # Scale boxes to original image dimensions
    if len(detections):

        detections[:, :4] = ops.scale_boxes(
            input_tensor.shape[2:],
            detections[:, :4],
            original.shape[:2],
        ).round()

        pred_boxes = (
            detections[:, :4]
            .cpu()
            .numpy()
            .astype(float)
        )

        pred_conf = (
            detections[:, 4]
            .cpu()
            .numpy()
            .astype(float)
        )

        pred_cls = (
            detections[:, 5]
            .cpu()
            .numpy()
            .astype(int)
        )

    else:

        pred_boxes = np.empty(
            (0, 4),
            dtype=float,
        )

        pred_cls = np.empty(
            (0,),
            dtype=int,
        )

        pred_conf = np.empty(
            (0,),
            dtype=float,
        )

    return original, pred_boxes, pred_cls, pred_conf


# ============================================================
# LOAD SAVED PREDICTIONS
# ============================================================

def load_saved_records(path):

    raw = json.loads(path.read_text())

    records = []

    for rec in raw:

        records.append({
            "image": rec["image"],

            "gt_boxes": np.asarray(
                rec["gt_boxes"],
                dtype=float,
            ).reshape(-1, 4),

            "gt_cls": np.asarray(
                rec["gt_cls"],
                dtype=int,
            ),

            "pred_boxes": np.asarray(
                rec["pred_boxes"],
                dtype=float,
            ).reshape(-1, 4),

            "pred_cls": np.asarray(
                rec["pred_cls"],
                dtype=int,
            ),

            "pred_conf": np.asarray(
                rec["pred_conf"],
                dtype=float,
            ),

            "correct": np.asarray(
                rec["correct"],
                dtype=bool,
            ).reshape(-1, len(IOU_THRESHOLDS)),

            "inference_ms": rec.get(
                "inference_ms",
                None,
            ),
        })

    return records


# ============================================================
# SAVE PREDICTIONS
# ============================================================

def save_records(path, records):

    serializable = []

    for rec in records:

        serializable.append({
            key: (
                value.tolist()
                if isinstance(value, np.ndarray)
                else value
            )
            for key, value in rec.items()
        })

    with path.open("w") as f:
        json.dump(serializable, f)


# ============================================================
# EVALUATE ONE MODEL
# ============================================================

def evaluate_model(
    model_name,
    format_name,
    model_path,
    images,
):

    config_name = f"{model_name}_{format_name}"

    prediction_file = (
        OUTPUT / f"{config_name}_predictions.json"
    )

    metrics_file = (
        OUTPUT / f"{config_name}_metrics.json"
    )

    inference_times = []

    # --------------------------------------------------------
    # Load cached predictions if available
    # --------------------------------------------------------

    use_cache = False

    if prediction_file.exists():

        print(
            f"\nLoading cached predictions: {config_name}"
        )

        records = load_saved_records(
            prediction_file
        )

        if (
            len(records) == EXPECTED_IMAGES
            and all(
                rec["inference_ms"] is not None
                for rec in records
            )
        ):

            use_cache = True

            inference_times = [
                float(rec["inference_ms"])
                for rec in records
            ]

        else:

            print(
                "Cache incomplete or missing latency data. "
                "Re-running evaluation."
            )

    # --------------------------------------------------------
    # Run ONNX inference
    # --------------------------------------------------------

    if not use_cache:

        print(
            f"\n========== EVALUATING {config_name} =========="
        )

        print("Model:", model_path)

        session_options = ort.SessionOptions()

        session_options.intra_op_num_threads = 1
        session_options.inter_op_num_threads = 1

        session_options.execution_mode = (
            ort.ExecutionMode.ORT_SEQUENTIAL
        )

        session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )

        input_info = session.get_inputs()[0]
        output_info = session.get_outputs()[0]

        print(
            "Input:",
            input_info.shape,
            input_info.type,
        )

        print(
            "Output:",
            output_info.shape,
            output_info.type,
        )

        # Warm-up
        print(f"Running {WARMUP_RUNS} warm-up iterations...")

        for _ in range(WARMUP_RUNS):

            run_inference(
                session,
                images[0],
            )

        records = []

        start_time = time.time()

        # ----------------------------------------------------
        # Evaluate all test images
        # ----------------------------------------------------

        for index, image_path in enumerate(
            images,
            start=1,
        ):

            # Measure preprocessing + inference + NMS
            inference_start = time.perf_counter()

            _, pred_boxes, pred_cls, pred_conf = (
                run_inference(
                    session,
                    image_path,
                )
            )

            inference_end = time.perf_counter()

            inference_ms = (
                inference_end - inference_start
            ) * 1000

            inference_times.append(inference_ms)

            # Load original image dimensions
            image = cv2.imread(str(image_path))

            if image is None:
                raise RuntimeError(
                    f"Cannot read image: {image_path}"
                )

            h, w = image.shape[:2]

            # Load ground truth
            gt_boxes, gt_cls = load_gt(
                LABEL_DIR / f"{image_path.stem}.txt",
                w,
                h,
            )

            # Calculate class-aware correctness
            correct = class_aware_correct(
                gt_boxes,
                gt_cls,
                pred_boxes,
                pred_cls,
                pred_conf,
            )

            records.append({

                "image": image_path.name,

                "gt_boxes": gt_boxes,
                "gt_cls": gt_cls,

                "pred_boxes": pred_boxes,
                "pred_cls": pred_cls,
                "pred_conf": pred_conf,

                "correct": correct,

                "inference_ms": float(inference_ms),
            })

            if (
                index % 25 == 0
                or index == len(images)
            ):

                print(
                    f"Processed {index}/{len(images)} "
                    f"| elapsed: "
                    f"{time.time() - start_time:.1f}s"
                )

        # Save predictions
        save_records(
            prediction_file,
            records,
        )

        print(
            "Predictions saved:",
            prediction_file,
        )

        del session

    # --------------------------------------------------------
    # Validate record count
    # --------------------------------------------------------

    if len(records) != EXPECTED_IMAGES:

        raise RuntimeError(
            f"{config_name}: expected "
            f"{EXPECTED_IMAGES} records, "
            f"got {len(records)}"
        )

    # --------------------------------------------------------
    # Calculate evaluation metrics
    # --------------------------------------------------------

    metrics = calculate_metrics(
        records,
        np.ones(len(records), dtype=int),
    )

    # --------------------------------------------------------
    # Calculate model size
    # --------------------------------------------------------

    file_size_mb = (
        model_path.stat().st_size
        / (1024 * 1024)
    )

    # --------------------------------------------------------
    # Calculate inference performance
    # --------------------------------------------------------

    mean_latency = float(
        np.mean(inference_times)
    )

    median_latency = float(
        np.median(inference_times)
    )

    p95_latency = float(
        np.percentile(inference_times, 95)
    )

    throughput = (
        1000 / mean_latency
        if mean_latency > 0
        else 0
    )

    # --------------------------------------------------------
    # Create summary
    # --------------------------------------------------------

    summary = {

        "config": config_name,

        "model": model_name,

        "format": format_name,

        "test_images": len(records),

        "onnx_size_mb": round(
            file_size_mb,
            4,
        ),

        **metrics,

        "inference_latency_mean_ms": round(
            mean_latency,
            4,
        ),

        "inference_latency_median_ms": round(
            median_latency,
            4,
        ),

        "inference_latency_p95_ms": round(
            p95_latency,
            4,
        ),

        "throughput_fps": round(
            throughput,
            4,
        ),

        "inference_confidence": INFERENCE_CONF,

        "ordinal_confidence": ORDINAL_CONF,

        "nms_iou": NMS_IOU,

        "matching_iou": MATCH_IOU,

        "image_size": IMAGE_SIZE,

        "runtime": (
            "ONNX Runtime CPUExecutionProvider"
        ),

        "warmup_runs": WARMUP_RUNS,

        "latency_measurement": (
            "Preprocessing + ONNX inference + NMS"
        ),
    }

    # Save metrics
    with metrics_file.open("w") as f:

        json.dump(
            summary,
            f,
            indent=4,
        )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print(
        f"\n========== RESULTS {config_name} =========="
    )

    for key, value in summary.items():

        print(f"{key}: {value}")

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    images = get_images()

    print("=" * 65)
    print("C0 ONNX FINAL TEST EVALUATION")
    print("=" * 65)

    print("Test images:", len(images))
    print("Classes:", CLASSES)
    print("Image size:", IMAGE_SIZE)
    print("ONNX Runtime:", ort.__version__)

    print(
        "Execution provider:",
        "CPUExecutionProvider",
    )

    all_summaries = []

    # --------------------------------------------------------
    # Evaluate 4 models x 3 formats
    # --------------------------------------------------------

    for model_name in MODEL_NAMES:

        for format_name, filename in FORMATS:

            model_path = (
                ONNX_ROOT
                / model_name
                / filename
            )

            if not model_path.exists():

                raise FileNotFoundError(
                    f"ONNX model not found: {model_path}"
                )

            summary = evaluate_model(
                model_name,
                format_name,
                model_path,
                images,
            )

            all_summaries.append(summary)

            # Save partial CSV after each model
            summary_path = (
                OUTPUT / "onnx_summary_partial.csv"
            )

            pd.DataFrame(
                all_summaries
            ).to_csv(
                summary_path,
                index=False,
            )

    # --------------------------------------------------------
    # Save final summary
    # --------------------------------------------------------

    final_df = pd.DataFrame(
        all_summaries
    )

    final_csv = (
        OUTPUT / "onnx_summary.csv"
    )

    final_json = (
        OUTPUT / "onnx_summary.json"
    )

    final_df.to_csv(
        final_csv,
        index=False,
    )

    with final_json.open("w") as f:

        json.dump(
            all_summaries,
            f,
            indent=4,
        )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print(
        "\n========== ALL ONNX EVALUATIONS COMPLETED =========="
    )

    print("CSV:", final_csv)
    print("JSON:", final_json)

    columns = [

        "config",

        "onnx_size_mb",

        "detection_precision",

        "detection_recall",

        "detection_f1",

        "mAP50",

        "mAP50_95",

        "exact_class_accuracy",

        "within_one_class_accuracy",

        "quadratic_weighted_kappa",

        "inference_latency_mean_ms",

        "inference_latency_median_ms",

        "inference_latency_p95_ms",

        "throughput_fps",
    ]

    print("\nFINAL COMPARISON TABLE")

    print(
        final_df[columns].to_string(
            index=False
        )
    )


if __name__ == "__main__":

    main()
