from pathlib import Path
import shutil
import random
import cv2
import numpy as np

ROOT = Path.home() / "TA_Dental_Caries"
SOURCE = ROOT / "datasets/experiments/C1"
DEST = ROOT / "datasets/experiments/C2"

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def transform_boxes(lines, width, height, matrix, flipped):
    output = []

    for line in lines:
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"Format label tidak valid: {line}")

        class_id = values[0]
        cx, cy, bw, bh = map(float, values[1:])

        x1 = (cx - bw / 2) * width
        y1 = (cy - bh / 2) * height
        x2 = (cx + bw / 2) * width
        y2 = (cy + bh / 2) * height

        corners = np.array([
            [x1, y1, 1],
            [x2, y1, 1],
            [x2, y2, 1],
            [x1, y2, 1],
        ], dtype=np.float32)

        transformed = corners @ matrix.T

        if flipped:
            transformed[:, 0] = (width - 1) - transformed[:, 0]

        new_x1 = max(0.0, float(transformed[:, 0].min()))
        new_y1 = max(0.0, float(transformed[:, 1].min()))
        new_x2 = min(float(width), float(transformed[:, 0].max()))
        new_y2 = min(float(height), float(transformed[:, 1].max()))

        new_w = new_x2 - new_x1
        new_h = new_y2 - new_y1

        if new_w <= 1 or new_h <= 1:
            continue

        new_cx = (new_x1 + new_x2) / 2 / width
        new_cy = (new_y1 + new_y2) / 2 / height

        new_cx = np.clip(new_cx, 0.0, 1.0)
        new_cy = np.clip(new_cy, 0.0, 1.0)
        new_w_norm = np.clip(new_w / width, 0.0, 1.0)
        new_h_norm = np.clip(new_h / height, 0.0, 1.0)

        output.append(
            f"{class_id} {new_cx:.8f} {new_cy:.8f} "
            f"{new_w_norm:.8f} {new_h_norm:.8f}"
        )

    return output


def augment_image(image):
    height, width = image.shape[:2]

    angle = random.uniform(-15.0, 15.0)
    brightness = random.uniform(0.9, 1.1)
    flipped = random.random() < 0.5

    matrix = cv2.getRotationMatrix2D(
        (width / 2, height / 2), angle, 1.0
    )

    rotated = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    if flipped:
        rotated = cv2.flip(rotated, 1)

    adjusted = np.clip(
        rotated.astype(np.float32) * brightness,
        0,
        255,
    ).astype(np.uint8)

    return adjusted, matrix, flipped


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Dataset C1 tidak ditemukan: {SOURCE}")

    if DEST.exists():
        raise FileExistsError(
            f"{DEST} sudah ada. Script dihentikan agar data tidak tertimpa."
        )

    print("Menyalin C1 ke C2...")
    shutil.copytree(SOURCE, DEST)

    # Perbarui path data.yaml agar menunjuk ke C2
    data_yaml = DEST / "data.yaml"
    content = data_yaml.read_text()
    content = content.replace(str(SOURCE), str(DEST))
    data_yaml.write_text(content)

    print("Path data.yaml C2 berhasil diperbarui.")

    image_dir = DEST / "train/images"
    label_dir = DEST / "train/labels"

    images = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    augmented = 0
    empty_labels = 0
    skipped_boxes = 0

    print(f"Jumlah gambar training C1: {len(images)}")

    for index, image_path in enumerate(images, start=1):
        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            raise FileNotFoundError(f"Label tidak ditemukan: {label_path}")

        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Gambar gagal dibaca: {image_path}")

        height, width = image.shape[:2]

        original_lines = [
            line.strip()
            for line in label_path.read_text().splitlines()
            if line.strip()
        ]

        if not original_lines:
            empty_labels += 1

        augmented_image, matrix, flipped = augment_image(image)

        new_lines = transform_boxes(
            original_lines,
            width,
            height,
            matrix,
            flipped,
        )

        skipped_boxes += len(original_lines) - len(new_lines)

        new_stem = f"{image_path.stem}_aug"
        new_image_path = image_dir / f"{new_stem}{image_path.suffix}"
        new_label_path = label_dir / f"{new_stem}.txt"

        if new_image_path.exists() or new_label_path.exists():
            raise FileExistsError(f"Nama hasil augmentasi sudah ada: {new_stem}")

        if not cv2.imwrite(str(new_image_path), augmented_image):
            raise IOError(f"Gagal menyimpan gambar: {new_image_path}")

        new_label_path.write_text(
            "\n".join(new_lines) + ("\n" if new_lines else "")
        )

        augmented += 1

        if index % 500 == 0:
            print(f"Progress: {index}/{len(images)}")

    print("\nAUGMENTASI C2 SELESAI")
    print("Gambar asli:", len(images))
    print("Gambar augmentasi:", augmented)
    print("Total training:", len(images) + augmented)
    print("Gambar dengan label kosong:", empty_labels)
    print("Bounding box yang terpotong/hilang:", skipped_boxes)
    print("Seed:", SEED)
    print("Output:", DEST)


if __name__ == "__main__":
    main()
