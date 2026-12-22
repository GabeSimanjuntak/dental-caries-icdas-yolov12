from pathlib import Path
import csv
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "bab4_validation"

RUNS = [
    # Training awal: online augmentation
    ("C0_online_seed42", "runs/final_training/c0_final", "C0"),
    ("C1_online_seed42", "runs/final_training/c1_final", "C1"),
    ("C2_online_seed42", "runs/final_training/c2_final", "C2"),
    ("C3_online_seed42", "runs/final_training/c3_final", "C3"),

    # Training awal: tanpa online augmentation
    ("C0_no_online_seed42", "runs/final_training_no_online_aug/c0_final", "C0"),
    ("C1_no_online_seed42", "runs/final_training_no_online_aug/c1_final", "C1"),
    ("C2_no_online_seed42", "runs/final_training_no_online_aug/c2_final", "C2"),
    ("C3_no_online_seed42", "runs/final_training_no_online_aug/c3_final", "C3"),

    # Tambahan online augmentation
    ("C0_online_seed123", "runs/revision_training/c0_online_aug/C0_seed123", "C0"),
    ("C0_online_seed456", "runs/revision_training/c0_online_aug/C0_seed456", "C0"),

    # Tambahan tanpa online augmentation
    ("C0_no_online_seed123", "runs/revision_training/no_online_aug/C0_seed123", "C0"),
    ("C0_no_online_seed456", "runs/revision_training/no_online_aug/C0_seed456", "C0"),
    ("C2_no_online_seed123", "runs/revision_training/no_online_aug/C2_seed123", "C2"),
    ("C2_no_online_seed456", "runs/revision_training/no_online_aug/C2_seed456", "C2"),

    # Multiseed C1 dan C3
    ("C1_no_online_seed123", "runs/validation_multiseed/C1_seed123", "C1"),
    ("C1_no_online_seed456", "runs/validation_multiseed/C1_seed456", "C1"),
    ("C3_no_online_seed123", "runs/validation_multiseed/C3_seed123", "C3"),
    ("C3_no_online_seed456", "runs/validation_multiseed/C3_seed456", "C3"),
]

OUT.mkdir(parents=True, exist_ok=True)
summary_rows = []

def as_list(values):
    if values is None:
        return []
    return np.asarray(values).reshape(-1).tolist()

for index, (run_name, run_dir, config) in enumerate(RUNS, start=1):
    print("\n" + "=" * 70)
    print(f"[{index}/{len(RUNS)}] {run_name}")
    print("=" * 70)

    checkpoint = ROOT / run_dir / "weights" / "best.pt"
    data_yaml = ROOT / "datasets" / "experiments" / config / "data.yaml"

    if not checkpoint.is_file():
        print(f"[SKIP] Checkpoint tidak ditemukan: {checkpoint}")
        continue
    if not data_yaml.is_file():
        print(f"[SKIP] data.yaml tidak ditemukan: {data_yaml}")
        continue

    model = YOLO(str(checkpoint))

    metrics = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        plots=True,
        project=str(OUT),
        name=run_name,
        exist_ok=True,
        verbose=False,
    )

    box = metrics.box
    row = {
        "run": run_name,
        "config": config,
        "precision": float(box.mp),
        "recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
    }
    summary_rows.append(row)

    # Ekspor metrik per kelas
    names = model.names
    p_values = as_list(box.p)
    r_values = as_list(box.r)
    ap50_values = as_list(box.ap50)
    ap5095_values = as_list(box.ap)

    class_count = len(names)
    per_class_path = OUT / run_name / "per_class_metrics.csv"
    per_class_path.parent.mkdir(parents=True, exist_ok=True)

    with per_class_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "precision", "recall",
                         "AP50", "AP50_95"])

        for class_id in range(class_count):
            ap50 = ap50_values[class_id] if class_id < len(ap50_values) else 0.0
            ap5095 = ap5095_values[class_id] if class_id < len(ap5095_values) else 0.0
            precision = p_values[class_id] if class_id < len(p_values) else 0.0
            recall = r_values[class_id] if class_id < len(r_values) else 0.0
            class_name = names[class_id]

            writer.writerow([
                class_id, class_name, precision, recall, ap50, ap5095
            ])

    print(f"Precision : {box.mp:.6f}")
    print(f"Recall    : {box.mr:.6f}")
    print(f"mAP50     : {box.map50:.6f}")
    print(f"mAP50-95  : {box.map:.6f}")
    print(f"Per-class: {per_class_path}")

# Simpan rekap seluruh model
summary_path = OUT / "validation_summary.csv"
with summary_path.open("w", newline="") as f:
    fields = ["run", "config", "precision", "recall", "mAP50", "mAP50_95"]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(summary_rows)

print("\n" + "=" * 70)
print("EVALUASI BATCH SELESAI")
print(f"Berhasil dievaluasi: {len(summary_rows)}/{len(RUNS)}")
print(f"Rekap: {summary_path}")
print("=" * 70)
