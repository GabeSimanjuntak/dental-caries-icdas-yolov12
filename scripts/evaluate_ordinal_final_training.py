
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import linear_sum_assignment
from sklearn.metrics import confusion_matrix, cohen_kappa_score
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

CONFIGS = {
    "C0": ROOT / "runs/final_training/c0_final/weights/best.pt",
    "C1": ROOT / "runs/final_training/c1_final/weights/best.pt",
    "C2": ROOT / "runs/final_training/c2_final/weights/best.pt",
    "C3": ROOT / "runs/final_training/c3_final/weights/best.pt",
}

DATASETS = {
    name: ROOT / f"datasets/experiments/{name}"
    for name in CONFIGS
}

OUTPUT = ROOT / "results/revision_supervisor/final_test_ordinal_c0_c3"

CLASSES = ["D0", "D1", "D2", "D3", "D4", "D5", "D6"]

IMAGE_SIZE = 640
CONF_THRESHOLD = 0.25
NMS_IOU = 0.70
MATCH_IOU = 0.50
BATCH_SIZE = 8
DEVICE = 0


def load_ground_truth(label_path, width, height):
    boxes = []
    classes = []

    if not label_path.exists():
        raise FileNotFoundError(f"Label tidak ditemukan: {label_path}")

    with label_path.open("r") as f:
        for line in f:
            values = line.strip().split()

            if not values:
                continue

            if len(values) != 5:
                raise ValueError(
                    f"Format label tidak valid: {label_path}: {line}"
                )

            cls, xc, yc, bw, bh = map(float, values)
            cls = int(cls)

            if not 0 <= cls < len(CLASSES):
                raise ValueError(f"Class ID tidak valid: {cls}")

            x1 = (xc - bw / 2) * width
            y1 = (yc - bh / 2) * height
            x2 = (xc + bw / 2) * width
            y2 = (yc + bh / 2) * height

            boxes.append([x1, y1, x2, y2])
            classes.append(cls)

    return (
        np.asarray(boxes, dtype=float).reshape(-1, 4),
        np.asarray(classes, dtype=int),
    )


def calculate_iou_matrix(gt_boxes, pred_boxes):
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return np.zeros((len(gt_boxes), len(pred_boxes)))

    gt = gt_boxes[:, None, :]
    pred = pred_boxes[None, :, :]

    x1 = np.maximum(gt[:, :, 0], pred[:, :, 0])
    y1 = np.maximum(gt[:, :, 1], pred[:, :, 1])
    x2 = np.minimum(gt[:, :, 2], pred[:, :, 2])
    y2 = np.minimum(gt[:, :, 3], pred[:, :, 3])

    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

    gt_area = (
        (gt[:, :, 2] - gt[:, :, 0])
        * (gt[:, :, 3] - gt[:, :, 1])
    )

    pred_area = (
        (pred[:, :, 2] - pred[:, :, 0])
        * (pred[:, :, 3] - pred[:, :, 1])
    )

    union = gt_area + pred_area - intersection

    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection),
        where=union > 0,
    )


def match_detections(gt_boxes, pred_boxes):
    iou_matrix = calculate_iou_matrix(gt_boxes, pred_boxes)

    if iou_matrix.size == 0:
        return [], list(range(len(gt_boxes))), list(range(len(pred_boxes)))

    # Maksimalkan jumlah pasangan valid (IoU >= MATCH_IOU),
    # kemudian maksimalkan total IoU.
    valid = iou_matrix >= MATCH_IOU

    reward = np.where(
        valid,
        1.0 + iou_matrix,
        -1_000_000.0,
    )

    gt_indices, pred_indices = linear_sum_assignment(-reward)

    matches = []
    matched_gt = set()
    matched_pred = set()

    for gi, pi in zip(gt_indices, pred_indices):
        if valid[gi, pi]:
            matches.append((gi, pi, float(iou_matrix[gi, pi])))
            matched_gt.add(gi)
            matched_pred.add(pi)

    unmatched_gt = [
        i for i in range(len(gt_boxes))
        if i not in matched_gt
    ]

    unmatched_pred = [
        i for i in range(len(pred_boxes))
        if i not in matched_pred
    ]

    return matches, unmatched_gt, unmatched_pred


def save_confusion_matrix(matrix, config):
    fig, ax = plt.subplots(figsize=(8, 7))

    image = ax.imshow(matrix, interpolation="nearest")
    fig.colorbar(image, ax=ax)

    ax.set(
        xticks=np.arange(len(CLASSES)),
        yticks=np.arange(len(CLASSES)),
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        xlabel="Predicted Class",
        ylabel="Ground Truth Class",
        title=f"{config} - Ordinal Confusion Matrix",
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    threshold = matrix.max() / 2 if matrix.size and matrix.max() else 0

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j, i, str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > threshold else "black",
            )

    fig.tight_layout()

    fig.savefig(
        OUTPUT / f"{config}_confusion_matrix.png",
        dpi=200,
    )

    plt.close(fig)


def evaluate_config(config, checkpoint, dataset):
    print(f"\n{'=' * 60}")
    print(f"Evaluating {config}")
    print(f"Checkpoint: {checkpoint}")
    print(f"{'=' * 60}")

    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {checkpoint}")

    image_dir = dataset / "test/images"
    label_dir = dataset / "test/labels"

    # Hanya mengambil gambar validation.
    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not images:
        raise RuntimeError(f"Tidak ada gambar validation: {image_dir}")

    print(f"Validation images: {len(images)}")

    model = YOLO(str(checkpoint))

    y_true = []
    y_pred = []

    records = []

    total_gt = 0
    total_predictions = 0
    total_matches = 0

    for start in range(0, len(images), BATCH_SIZE):
        batch_images = images[start:start + BATCH_SIZE]

        results = model.predict(
            source=[str(p) for p in batch_images],
            imgsz=IMAGE_SIZE,
            conf=CONF_THRESHOLD,
            iou=NMS_IOU,
            device=DEVICE,
            batch=BATCH_SIZE,
            stream=False,
            verbose=False,
        )

        for result in results:
            image_path = Path(result.path)
            label_path = label_dir / f"{image_path.stem}.txt"

            height, width = result.orig_shape

            gt_boxes, gt_classes = load_ground_truth(
                label_path, width, height
            )

            if result.boxes is not None and len(result.boxes) > 0:
                pred_boxes = (
                    result.boxes.xyxy.cpu().numpy().astype(float)
                )
                pred_classes = (
                    result.boxes.cls.cpu().numpy().astype(int)
                )
                pred_conf = (
                    result.boxes.conf.cpu().numpy().astype(float)
                )
            else:
                pred_boxes = np.empty((0, 4))
                pred_classes = np.empty((0,), dtype=int)
                pred_conf = np.empty((0,), dtype=float)

            matches, unmatched_gt, unmatched_pred = match_detections(
                gt_boxes, pred_boxes
            )

            total_gt += len(gt_boxes)
            total_predictions += len(pred_boxes)
            total_matches += len(matches)

            for gi, pi, iou in matches:
                true_class = int(gt_classes[gi])
                pred_class = int(pred_classes[pi])

                y_true.append(true_class)
                y_pred.append(pred_class)

                records.append({
                    "config": config,
                    "image": image_path.name,
                    "status": "matched",
                    "gt_class": CLASSES[true_class],
                    "pred_class": CLASSES[pred_class],
                    "iou": iou,
                    "confidence": float(pred_conf[pi]),
                    "class_distance": abs(true_class - pred_class),
                })

            for gi in unmatched_gt:
                records.append({
                    "config": config,
                    "image": image_path.name,
                    "status": "false_negative",
                    "gt_class": CLASSES[int(gt_classes[gi])],
                    "pred_class": None,
                    "iou": None,
                    "confidence": None,
                    "class_distance": None,
                })

            for pi in unmatched_pred:
                records.append({
                    "config": config,
                    "image": image_path.name,
                    "status": "false_positive",
                    "gt_class": None,
                    "pred_class": CLASSES[int(pred_classes[pi])],
                    "iou": None,
                    "confidence": float(pred_conf[pi]),
                    "class_distance": None,
                })

        print(
            f"Processed {min(start + BATCH_SIZE, len(images))}"
            f"/{len(images)} images"
        )

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES))),
    )

    if len(y_true):
        exact_accuracy = float(np.mean(y_true == y_pred))
        tolerance_accuracy = float(
            np.mean(np.abs(y_true - y_pred) <= 1)
        )

        kappa = cohen_kappa_score(
            y_true,
            y_pred,
            labels=list(range(len(CLASSES))),
            weights="quadratic",
        )
    else:
        exact_accuracy = float("nan")
        tolerance_accuracy = float("nan")
        kappa = float("nan")

    detection_precision = (
        total_matches / total_predictions
        if total_predictions else 0.0
    )

    detection_recall = (
        total_matches / total_gt
        if total_gt else 0.0
    )

    summary = {
        "config": config,
        "test_images": len(images),
        "ground_truth_objects": total_gt,
        "predicted_objects": total_predictions,
        "matched_objects": total_matches,
        "false_positives": total_predictions - total_matches,
        "false_negatives": total_gt - total_matches,
        "detection_precision": detection_precision,
        "detection_recall": detection_recall,
        "exact_class_accuracy": exact_accuracy,
        "within_one_class_accuracy": tolerance_accuracy,
        "quadratic_weighted_kappa": (
            float(kappa) if np.isfinite(kappa) else None
        ),
        "confidence_threshold": CONF_THRESHOLD,
        "nms_iou": NMS_IOU,
        "matching_iou": MATCH_IOU,
        "image_size": IMAGE_SIZE,
    }

    pd.DataFrame(records).to_csv(
        OUTPUT / f"{config}_instance_results.csv",
        index=False,
    )

    pd.DataFrame(
        matrix,
        index=CLASSES,
        columns=CLASSES,
    ).to_csv(
        OUTPUT / f"{config}_confusion_matrix.csv"
    )

    save_confusion_matrix(matrix, config)

    with (OUTPUT / f"{config}_metrics.json").open("w") as f:
        json.dump(summary, f, indent=4)

    print("\nRESULT:")
    for key, value in summary.items():
        print(f"{key}: {value}")

    return summary


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    all_summaries = []

    for config in ["C0", "C1", "C2", "C3"]:
        summary = evaluate_config(
            config,
            CONFIGS[config],
            DATASETS[config],
        )
        all_summaries.append(summary)

    summary_df = pd.DataFrame(all_summaries)

    summary_df.to_csv(
        OUTPUT / "summary_ordinal_C0_C3.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("ORDINAL EVALUATION COMPLETED")
    print("=" * 60)

    print(summary_df.to_string(index=False))
    print(f"\nOutput directory: {OUTPUT}")


if __name__ == "__main__":
    main()
