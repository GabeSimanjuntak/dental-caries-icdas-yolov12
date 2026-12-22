from pathlib import Path
import shutil
import csv
import yaml

PROJECT = Path.home() / "TA_Dental_Caries"
DATASETS = PROJECT / "datasets"

BASE = DATASETS / "original/dental-caries.v19i.yolov12"
ADDITIONAL = DATASETS / "additional_icdas"
EXPERIMENTS = DATASETS / "experiments"

MANIFEST = ADDITIONAL / "selected_D1_D2_train.txt"
EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
SPLITS = ["train", "valid", "test"]
CLASS_NAMES = ["D0", "D1", "D2", "D3", "D4", "D5", "D6"]


def find_image(folder, stem):
    matches = [
        folder / f"{stem}{ext}"
        for ext in EXTENSIONS
        if (folder / f"{stem}{ext}").is_file()
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Gambar {stem}: ditemukan {len(matches)} file yang cocok."
        )

    return matches[0]


def convert_label_line(line, filename):
    values = line.split()

    if len(values) == 5:
        class_id = int(values[0])
        coords = [float(v) for v in values[1:]]
        if class_id not in range(7):
            raise ValueError(f"ID kelas tidak valid: {filename}")
        if not all(0 <= v <= 1 for v in coords):
            raise ValueError(f"Koordinat tidak valid: {filename}")
        if coords[2] <= 0 or coords[3] <= 0:
            raise ValueError(f"Ukuran bounding box tidak valid: {filename}")
        return " ".join(values), False

    # Format polygon: class_id x1 y1 x2 y2 ... xn yn
    if len(values) < 7 or (len(values) - 1) % 2 != 0:
        raise ValueError(f"Format anotasi tidak dikenali: {filename}")

    class_id = int(values[0])
    coords = [float(v) for v in values[1:]]

    if class_id not in range(7):
        raise ValueError(f"ID kelas tidak valid: {filename}")
    if not all(0 <= v <= 1 for v in coords):
        raise ValueError(f"Koordinat polygon tidak valid: {filename}")

    xs = coords[0::2]
    ys = coords[1::2]

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    width = x_max - x_min
    height = y_max - y_min

    if width <= 0 or height <= 0:
        raise ValueError(f"Polygon tidak membentuk area: {filename}")

    bbox = [
        (x_min + x_max) / 2,
        (y_min + y_max) / 2,
        width,
        height,
    ]

    converted = str(class_id) + " " + " ".join(
        f"{value:.10f}" for value in bbox
    )
    return converted, True


def prepare_base(target):
    for split in SPLITS:
        for kind in ["images", "labels"]:
            source = BASE / split / kind
            destination = target / split / kind

            if not source.is_dir():
                raise FileNotFoundError(source)

            shutil.copytree(source, destination)


def write_yaml(target):
    config = {
        "path": str(target),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 7,
        "names": CLASS_NAMES,
    }

    with (target / "data.yaml").open("w") as file:
        yaml.safe_dump(config, file, sort_keys=False)


def main():
    c0 = EXPERIMENTS / "C0"
    c1 = EXPERIMENTS / "C1"

    # Jangan menimpa eksperimen yang sudah berisi data.
    for target in [c0, c1]:
        if any(target.iterdir()):
            raise RuntimeError(
                f"{target} tidak kosong. Proses dihentikan agar data tidak tertimpa."
            )

    selected = MANIFEST.read_text().splitlines()

    if len(selected) != 532 or len(set(selected)) != 532:
        raise ValueError("Manifest harus berisi tepat 532 nama unik.")

    # Validasi seluruh sumber sebelum penyalinan.
    for split in SPLITS:
        for name in [
            p.stem for p in (BASE / split / "images").iterdir()
            if p.is_file()
        ]:
            find_image(BASE / split / "images", name)

    for name in selected:
        find_image(ADDITIONAL / "train/images", name)
        label = ADDITIONAL / "train/labels" / f"{name}.txt"
        if not label.is_file():
            raise FileNotFoundError(label)

    # Pastikan tidak ada nama gambar yang bertabrakan di train.
    base_stems = {
        p.stem for p in (BASE / "train/images").iterdir() if p.is_file()
    }
    if base_stems.intersection(selected):
        raise ValueError("Ada nama file tambahan yang bertabrakan dengan dataset utama.")

    print("Menyalin dataset utama ke C0...")
    prepare_base(c0)
    write_yaml(c0)

    print("Menyalin dataset utama ke C1...")
    prepare_base(c1)
    write_yaml(c1)

    conversion_log = []

    print("Menambahkan 532 gambar tambahan ke C1...")
    for name in selected:
        source_image = find_image(ADDITIONAL / "train/images", name)
        source_label = ADDITIONAL / "train/labels" / f"{name}.txt"

        destination_image = c1 / "train/images" / source_image.name
        destination_label = c1 / "train/labels" / f"{name}.txt"

        shutil.copy2(source_image, destination_image)

        converted_lines = []
        for line_no, line in enumerate(source_label.read_text().splitlines(), 1):
            if not line.strip():
                continue

            converted, was_polygon = convert_label_line(
                line, f"{name}, baris {line_no}"
            )
            converted_lines.append(converted)

            if was_polygon:
                conversion_log.append({
                    "image": name,
                    "label_line": line_no,
                    "conversion": "polygon_to_yolo_bbox",
                })

        destination_label.write_text(
            "\n".join(converted_lines) +
            ("\n" if converted_lines else "")
        )

    log_path = c1 / "polygon_conversion_log.csv"
    with log_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["image", "label_line", "conversion"]
        )
        writer.writeheader()
        writer.writerows(conversion_log)

    print("\nPersiapan selesai.")
    print("C0 train:", len(list((c0 / "train/images").iterdir())))
    print("C1 train:", len(list((c1 / "train/images").iterdir())))
    print("Anotasi polygon dikonversi:", len(conversion_log))
    print("Log konversi:", log_path)


if __name__ == "__main__":
    main()
