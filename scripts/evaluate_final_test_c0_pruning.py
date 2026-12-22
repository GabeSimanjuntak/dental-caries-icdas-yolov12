from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import cohen_kappa_score
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CONFIGS = {
    "C0_Baseline":
        ROOT / "runs/final_training/c0_final/weights/best.pt",

    "C0_Pruning10_Finetuned":
        ROOT / "runs/compression/c0_panet_pruned_finetuned_corrected/c0_panet_pruned_10/weights/best.pt",

    "C0_Pruning20_Finetuned":
        ROOT / "runs/compression/c0_panet_pruned_finetuned_corrected/c0_panet_pruned_20/weights/best.pt",

    "C0_Pruning30_Finetuned":
        ROOT / "runs/compression/c0_panet_pruned_finetuned_corrected/c0_panet_pruned_30/weights/best.pt",
}

DATASETS = {
    name: ROOT / "datasets/experiments/C0"
    for name in CONFIGS
}

# Folder baru supaya prediksi/cache dari evaluasi lama tidak tercampur.
OUTPUT = ROOT / "results/final_test_c0_pruning_classaware_v2"

CLASSES = ["D0", "D1", "D2", "D3", "D4", "D5", "D6"]

IMAGE_SIZE = 640

# Ambang rendah untuk mengumpulkan kandidat prediksi bagi perhitungan AP/mAP.
INFERENCE_CONF = 0.001

# Ambang operasional untuk detection P/R/F1 dan analisis ordinal ICDAS.
ORDINAL_CONF = 0.25

# Pertahankan protokol IoU NMS dan matching pada 0.50.
NMS_IOU = 0.50
MATCH_IOU = 0.50

BATCH_SIZE = 8
DEVICE = 0
MAX_DET = 300

BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 2026
IOU_THRESHOLDS = np.arange(0.50, 0.96, 0.05)


# ============================================================
# DATA AND IOU
# ============================================================

def load_gt(path, width, height):
    boxes, classes = [], []

    if not path.exists():
        raise FileNotFoundError(path)

    for line in path.read_text().splitlines():
        values = line.split()
        if not values:
            continue
        if len(values) != 5:
            raise ValueError(f"Invalid YOLO label: {path}")

        cls_float, xc, yc, bw, bh = map(float, values)
        cls = int(cls_float)

        if cls_float != cls or cls < 0 or cls >= len(CLASSES):
            raise ValueError(f"Invalid class {cls_float}: {path}")

        boxes.append([
            (xc - bw / 2) * width,
            (yc - bh / 2) * height,
            (xc + bw / 2) * width,
            (yc + bh / 2) * height,
        ])
        classes.append(cls)

    return (
        np.asarray(boxes, dtype=float).reshape(-1, 4),
        np.asarray(classes, dtype=int),
    )


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=float)

    a = a[:, None, :]
    b = b[None, :, :]

    x1 = np.maximum(a[:, :, 0], b[:, :, 0])
    y1 = np.maximum(a[:, :, 1], b[:, :, 1])
    x2 = np.minimum(a[:, :, 2], b[:, :, 2])
    y2 = np.minimum(a[:, :, 3], b[:, :, 3])

    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

    area_a = (
        (a[:, :, 2] - a[:, :, 0])
        * (a[:, :, 3] - a[:, :, 1])
    )
    area_b = (
        (b[:, :, 2] - b[:, :, 0])
        * (b[:, :, 3] - b[:, :, 1])
    )

    union = area_a + area_b - inter

    return np.divide(
        inter,
        union,
        out=np.zeros_like(inter),
        where=union > 0,
    )


# ============================================================
# MATCHING
# ============================================================

def ordinal_match(gt_boxes, pred_boxes):
    """
    Class-agnostic spatial matching for ordinal ICDAS analysis.
    A pair is matched when IoU >= MATCH_IOU.
    """
    matrix = iou_matrix(gt_boxes, pred_boxes)

    if matrix.size == 0:
        return [], list(range(len(gt_boxes))), list(range(len(pred_boxes)))

    valid = matrix >= MATCH_IOU
    reward = np.where(valid, 1.0 + matrix, -1_000_000.0)

    gi, pi = linear_sum_assignment(-reward)

    matches = [
        (g, p, float(matrix[g, p]))
        for g, p in zip(gi, pi)
        if valid[g, p]
    ]

    used_gt = {x[0] for x in matches}
    used_pred = {x[1] for x in matches}

    return (
        matches,
        [i for i in range(len(gt_boxes)) if i not in used_gt],
        [i for i in range(len(pred_boxes)) if i not in used_pred],
    )


def class_aware_correct(gt_boxes, gt_cls, pred_boxes, pred_cls, pred_conf):
    """Class-aware greedy matching used for AP at each IoU threshold."""
    correct = np.zeros(
        (len(pred_boxes), len(IOU_THRESHOLDS)),
        dtype=bool,
    )

    matrix = iou_matrix(gt_boxes, pred_boxes)
    order = np.argsort(-pred_conf)

    for t_idx, threshold in enumerate(IOU_THRESHOLDS):
        used_gt = set()

        for pi in order:
            candidates = np.where(gt_cls == pred_cls[pi])[0]
            candidates = [
                gi for gi in candidates
                if gi not in used_gt and matrix[gi, pi] >= threshold
            ]

            if not candidates:
                continue

            best = max(candidates, key=lambda gi: matrix[gi, pi])
            correct[pi, t_idx] = True
            used_gt.add(best)

    return correct


def class_aware_counts(
    gt_boxes,
    gt_cls,
    pred_boxes,
    pred_cls,
    pred_conf,
    conf_threshold=ORDINAL_CONF,
):
    """
    One-to-one class-aware detection matching at MATCH_IOU.
    TP requires both sufficient IoU and the same class.
    """
    selected = np.where(pred_conf >= conf_threshold)[0]

    selected_boxes = pred_boxes[selected]
    selected_cls = pred_cls[selected]
    selected_conf = pred_conf[selected]

    matrix = iou_matrix(gt_boxes, selected_boxes)
    order = np.argsort(-selected_conf)

    used_gt = set()
    tp = 0
    per_class = {
        cls: {"gt": int(np.sum(gt_cls == cls)), "pred": 0, "tp": 0}
        for cls in range(len(CLASSES))
    }

    for cls in range(len(CLASSES)):
        per_class[cls]["pred"] = int(np.sum(selected_cls == cls))

    for pi in order:
        candidates = np.where(gt_cls == selected_cls[pi])[0]
        candidates = [
            gi for gi in candidates
            if gi not in used_gt and matrix[gi, pi] >= MATCH_IOU
        ]

        if not candidates:
            continue

        best = max(candidates, key=lambda gi: matrix[gi, pi])
        used_gt.add(best)
        tp += 1
        per_class[int(selected_cls[pi])]["tp"] += 1

    fp = len(selected) - tp
    fn = len(gt_boxes) - tp

    for cls in range(len(CLASSES)):
        per_class[cls]["fp"] = (
            per_class[cls]["pred"] - per_class[cls]["tp"]
        )
        per_class[cls]["fn"] = (
            per_class[cls]["gt"] - per_class[cls]["tp"]
        )

    return tp, fp, fn, per_class


# ============================================================
# AP / mAP
# ============================================================

def average_precision(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))

    points = np.linspace(0, 1, 101)
    return float(np.mean(np.interp(points, mrec, mpre)))


def calculate_map(records, weights):
    all_pred_conf = []
    all_pred_cls = []
    all_correct = []
    all_target_cls = []

    for idx, weight in enumerate(weights):
        if weight <= 0:
            continue

        rec = records[idx]
        repeat = int(weight)

        if len(rec["gt_cls"]):
            all_target_cls.extend(np.repeat(rec["gt_cls"], repeat))

        if len(rec["pred_cls"]):
            all_pred_conf.extend(np.repeat(rec["pred_conf"], repeat))
            all_pred_cls.extend(np.repeat(rec["pred_cls"], repeat))
            all_correct.extend(np.repeat(rec["correct"], repeat, axis=0))

    if not all_target_cls:
        return {"mAP50": None, "mAP50_95": None}

    target_cls = np.asarray(all_target_cls, dtype=int)
    pred_cls = np.asarray(all_pred_cls, dtype=int)
    pred_conf = np.asarray(all_pred_conf, dtype=float)

    if len(pred_cls):
        correct = np.asarray(all_correct, dtype=bool)
    else:
        correct = np.zeros((0, len(IOU_THRESHOLDS)), dtype=bool)

    aps = np.full((len(CLASSES), len(IOU_THRESHOLDS)), np.nan)

    for cls in range(len(CLASSES)):
        n_gt = int(np.sum(target_cls == cls))
        if n_gt == 0:
            continue

        mask = pred_cls == cls
        conf = pred_conf[mask]
        tp_matrix = correct[mask]

        if len(conf) == 0:
            aps[cls, :] = 0.0
            continue

        order = np.argsort(-conf)
        tp_matrix = tp_matrix[order]

        for t in range(len(IOU_THRESHOLDS)):
            tps = np.cumsum(tp_matrix[:, t].astype(float))
            fps = np.cumsum((~tp_matrix[:, t]).astype(float))

            recall = tps / n_gt
            precision = tps / np.maximum(tps + fps, 1e-12)
            aps[cls, t] = average_precision(recall, precision)

    return {
        "mAP50": float(np.nanmean(aps[:, 0])),
        "mAP50_95": float(np.nanmean(aps)),
    }


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(records, weights):
    total_gt = 0
    total_pred = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0

    per_class_totals = {
        cls: {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0}
        for cls in range(len(CLASSES))
    }

    ordinal_y_true = []
    ordinal_y_pred = []
    ordinal_match_count = 0

    for idx, weight in enumerate(weights):
        if weight <= 0:
            continue

        rec = records[idx]
        w = int(weight)

        gt_boxes = rec["gt_boxes"]
        gt_cls = rec["gt_cls"]
        pred_boxes = rec["pred_boxes"]
        pred_cls = rec["pred_cls"]
        pred_conf = rec["pred_conf"]

        total_gt += len(gt_cls) * w

        selected = np.where(pred_conf >= ORDINAL_CONF)[0]
        total_pred += len(selected) * w

        tp, fp, fn, class_counts = class_aware_counts(
            gt_boxes,
            gt_cls,
            pred_boxes,
            pred_cls,
            pred_conf,
            ORDINAL_CONF,
        )

        total_tp += tp * w
        total_fp += fp * w
        total_fn += fn * w

        for cls in range(len(CLASSES)):
            for key in ("gt", "pred", "tp", "fp", "fn"):
                per_class_totals[cls][key] += class_counts[cls][key] * w

        # Ordinal metrics intentionally use class-agnostic spatial matching.
        selected_boxes = pred_boxes[selected]
        matches, _, _ = ordinal_match(gt_boxes, selected_boxes)
        ordinal_match_count += len(matches) * w

        for gi, pi, _ in matches:
            ordinal_y_true.extend([int(gt_cls[gi])] * w)
            ordinal_y_pred.extend([int(pred_cls[selected[pi]])] * w)

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    per_class_results = {}
    for cls, values in per_class_totals.items():
        p_den = values["tp"] + values["fp"]
        r_den = values["tp"] + values["fn"]
        p = values["tp"] / p_den if p_den else 0.0
        r = values["tp"] / r_den if r_den else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0

        per_class_results[CLASSES[cls]] = {
            **values,
            "precision": p,
            "recall": r,
            "f1": f,
        }

    if ordinal_y_true:
        y_true = np.asarray(ordinal_y_true, dtype=int)
        y_pred = np.asarray(ordinal_y_pred, dtype=int)

        exact = float(np.mean(y_true == y_pred))
        within = float(np.mean(np.abs(y_true - y_pred) <= 1))

        qwk_value = cohen_kappa_score(
            y_true,
            y_pred,
            labels=list(range(len(CLASSES))),
            weights="quadratic",
        )
        qwk = float(qwk_value) if np.isfinite(qwk_value) else None
    else:
        exact = within = qwk = None

    ap = calculate_map(records, weights)

    return {
        "ground_truth_objects": total_gt,
        "predicted_objects_at_conf_0.25": total_pred,
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "detection_precision": precision,
        "detection_recall": recall,
        "detection_f1": f1,
        "per_class_detection": per_class_results,
        "ordinal_spatial_matches": ordinal_match_count,
        "exact_class_accuracy": exact,
        "within_one_class_accuracy": within,
        "quadratic_weighted_kappa": qwk,
        "mAP50": ap["mAP50"],
        "mAP50_95": ap["mAP50_95"],
    }


# ============================================================
# INFERENCE
# ============================================================

def infer_config(config):
    checkpoint = CONFIGS[config]
    dataset = DATASETS[config]
    image_dir = dataset / "test/images"
    label_dir = dataset / "test/labels"

    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if not image_dir.exists():
        raise FileNotFoundError(image_dir)

    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if len(images) != 450:
        raise RuntimeError(
            f"{config}: expected 450 images, got {len(images)}"
        )

    print(f"\n========== INFERENCE {config} ==========")
    print("Checkpoint:", checkpoint)
    print("Images:", len(images))

    model = YOLO(str(checkpoint))
    records = []

    for start in range(0, len(images), BATCH_SIZE):
        batch = images[start:start + BATCH_SIZE]

        results = model.predict(
            source=[str(p) for p in batch],
            imgsz=IMAGE_SIZE,
            conf=INFERENCE_CONF,
            iou=NMS_IOU,
            device=DEVICE,
            batch=BATCH_SIZE,
            max_det=MAX_DET,
            verbose=False,
        )

        for result in results:
            image_path = Path(result.path)
            h, w = result.orig_shape

            gt_boxes, gt_cls = load_gt(
                label_dir / f"{image_path.stem}.txt",
                w,
                h,
            )

            if result.boxes is not None and len(result.boxes):
                pred_boxes = result.boxes.xyxy.cpu().numpy().astype(float)
                pred_cls = result.boxes.cls.cpu().numpy().astype(int)
                pred_conf = result.boxes.conf.cpu().numpy().astype(float)
            else:
                pred_boxes = np.empty((0, 4), dtype=float)
                pred_cls = np.empty((0,), dtype=int)
                pred_conf = np.empty((0,), dtype=float)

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
            })

        print(
            f"Processed {min(start + BATCH_SIZE, len(images))}/{len(images)}"
        )

    if len(records) != 450:
        raise RuntimeError(
            f"{config}: expected 450 records, got {len(records)}"
        )

    return records


# ============================================================
# SAVE / LOAD PREDICTIONS
# ============================================================

def save_records(path, records):
    serializable = []

    for rec in records:
        serializable.append({
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in rec.items()
        })

    with path.open("w") as f:
        json.dump(serializable, f)


def load_records(path):
    raw = json.loads(path.read_text())
    records = []

    for rec in raw:
        records.append({
            "image": rec["image"],
            "gt_boxes": np.asarray(rec["gt_boxes"], dtype=float).reshape(-1, 4),
            "gt_cls": np.asarray(rec["gt_cls"], dtype=int),
            "pred_boxes": np.asarray(rec["pred_boxes"], dtype=float).reshape(-1, 4),
            "pred_cls": np.asarray(rec["pred_cls"], dtype=int),
            "pred_conf": np.asarray(rec["pred_conf"], dtype=float),
            "correct": np.asarray(rec["correct"], dtype=bool).reshape(
                -1, len(IOU_THRESHOLDS)
            ),
        })

    return records


# ============================================================
# BOOTSTRAP CONFIDENCE INTERVAL
# ============================================================

def bootstrap_ci(records):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(records)

    names = [
        "detection_precision",
        "detection_recall",
        "detection_f1",
        "mAP50",
        "mAP50_95",
        "exact_class_accuracy",
        "within_one_class_accuracy",
        "quadratic_weighted_kappa",
    ]

    samples = {name: [] for name in names}

    for b in range(BOOTSTRAP_REPS):
        sampled = rng.integers(0, n, size=n)
        weights = np.bincount(sampled, minlength=n)
        metrics = calculate_metrics(records, weights)

        for name in names:
            value = metrics[name]
            if value is not None and np.isfinite(value):
                samples[name].append(value)

        if (b + 1) % 100 == 0:
            print(f"Bootstrap: {b + 1}/{BOOTSTRAP_REPS}")

    rows = []
    for name, values in samples.items():
        values = np.asarray(values, dtype=float)

        rows.append({
            "metric": name,
            "bootstrap_replicates_valid": len(values),
            "mean": float(np.mean(values)) if len(values) else None,
            "ci_95_lower": (
                float(np.percentile(values, 2.5)) if len(values) else None
            ),
            "ci_95_upper": (
                float(np.percentile(values, 97.5)) if len(values) else None
            ),
        })

    return rows


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    all_summaries = []
    all_ci = []

    for config in CONFIGS:
        prediction_file = OUTPUT / f"{config}_predictions.json"

        # Output folder is new; cache is used only if it is already in this
        # explicitly versioned evaluation folder.
        if prediction_file.exists():
            print(f"\nMemuat prediksi tersimpan: {prediction_file}")
            records = load_records(prediction_file)
            if len(records) != 450:
                raise RuntimeError(
                    f"Cache {config} has {len(records)} records, expected 450"
                )
        else:
            records = infer_config(config)
            save_records(prediction_file, records)
            print("Prediksi disimpan:", prediction_file)

        weights = np.ones(len(records), dtype=int)
        metrics = calculate_metrics(records, weights)

        summary = {
            "config": config,
            "test_images": len(records),
            **metrics,
            "inference_confidence": INFERENCE_CONF,
            "ordinal_confidence": ORDINAL_CONF,
            "nms_iou": NMS_IOU,
            "matching_iou": MATCH_IOU,
            "image_size": IMAGE_SIZE,
            "max_det": MAX_DET,
        }

        all_summaries.append(summary)

        with (OUTPUT / f"{config}_metrics.json").open("w") as f:
            json.dump(summary, f, indent=4)

        print(f"\n========== METRICS {config} ==========")
        for key, value in summary.items():
            print(f"{key}: {value}")

        print(f"\n========== BOOTSTRAP {config} ==========")
        ci_rows = bootstrap_ci(records)

        for row in ci_rows:
            row["config"] = config
            all_ci.append(row)

        pd.DataFrame(ci_rows).to_csv(
            OUTPUT / f"{config}_bootstrap_ci_95.csv",
            index=False,
        )

        # Save partial progress after each configuration.
        pd.DataFrame(all_summaries).to_csv(
            OUTPUT / "summary_test_metrics_partial.csv",
            index=False,
        )
        pd.DataFrame(all_ci).to_csv(
            OUTPUT / "bootstrap_ci_95_partial.csv",
            index=False,
        )

    pd.DataFrame(all_summaries).to_csv(
        OUTPUT / "summary_test_metrics.csv",
        index=False,
    )
    pd.DataFrame(all_ci).to_csv(
        OUTPUT / "bootstrap_ci_95.csv",
        index=False,
    )

    protocol = {
        "dataset": "test",
        "images_per_config": 450,
        "classes": CLASSES,
        "image_size": IMAGE_SIZE,
        "inference_confidence_for_candidate_collection": INFERENCE_CONF,
        "operational_confidence_for_detection_and_ordinal": ORDINAL_CONF,
        "nms_iou": NMS_IOU,
        "matching_iou": MATCH_IOU,
        "max_det": MAX_DET,
        "bootstrap_replicates": BOOTSTRAP_REPS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_unit": "image",
        "iou_thresholds_for_ap": IOU_THRESHOLDS.tolist(),
        "detection_metrics": (
            "Class-aware one-to-one matching at confidence >= 0.25 "
            "and IoU >= 0.50."
        ),
        "ordinal_metrics": (
            "Class-agnostic one-to-one spatial matching at confidence >= 0.25 "
            "and IoU >= 0.50; ICDAS classes are compared only after spatial matching."
        ),
        "map_metrics": (
            "Class-aware AP using predictions collected at confidence >= 0.001 "
            "and IoU thresholds 0.50:0.95."
        ),
    }

    with (OUTPUT / "evaluation_protocol.json").open("w") as f:
        json.dump(protocol, f, indent=4)

    print("\nFINAL TEST EVALUATION COMPLETED")
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
