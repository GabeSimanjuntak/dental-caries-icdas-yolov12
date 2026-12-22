from pathlib import Path
import shutil
import cv2

ROOT = Path.home() / "TA_Dental_Caries"

SOURCE = ROOT / "datasets/experiments/C2"
DEST = ROOT / "datasets/experiments/C3"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Parameter CLAHE
CLIP_LIMIT = 2.0
TILE_GRID_SIZE = (8, 8)


def apply_clahe(image):
    # Konversi BGR ke LAB
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    # Pisahkan kanal L, A, dan B
    l_channel, a_channel, b_channel = cv2.split(lab)

    # Terapkan CLAHE hanya pada kanal L
    clahe = cv2.createCLAHE(
        clipLimit=CLIP_LIMIT,
        tileGridSize=TILE_GRID_SIZE
    )

    enhanced_l = clahe.apply(l_channel)

    # Gabungkan kembali kanal
    enhanced_lab = cv2.merge(
        (enhanced_l, a_channel, b_channel)
    )

    # Konversi kembali ke BGR
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(
            f"Dataset C2 tidak ditemukan: {SOURCE}"
        )

    if DEST.exists():
        raise FileExistsError(
            f"{DEST} sudah ada. Script dihentikan agar data tidak tertimpa."
        )

    print("Menyalin C2 ke C3...")
    shutil.copytree(SOURCE, DEST)

    # Perbarui path data.yaml
    data_yaml = DEST / "data.yaml"
    content = data_yaml.read_text()
    content = content.replace(str(SOURCE), str(DEST))
    data_yaml.write_text(content)

    print("Path data.yaml C3 berhasil diperbarui.")

    total_processed = 0

    # Terapkan CLAHE pada train, valid, dan test
    for split in ["train", "valid", "test"]:
        image_dir = DEST / split / "images"

        images = sorted(
            p for p in image_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        print(f"\nMemproses {split}: {len(images)} gambar")

        for index, image_path in enumerate(images, start=1):
            image = cv2.imread(str(image_path))

            if image is None:
                raise ValueError(
                    f"Gambar gagal dibaca: {image_path}"
                )

            enhanced = apply_clahe(image)

            if not cv2.imwrite(str(image_path), enhanced):
                raise IOError(
                    f"Gagal menyimpan gambar: {image_path}"
                )

            total_processed += 1

            if index % 500 == 0:
                print(f"Progress: {index}/{len(images)}")

    print("\nPEMBUATAN C3 SELESAI")
    print("Total gambar diproses:", total_processed)
    print("CLAHE clipLimit:", CLIP_LIMIT)
    print("CLAHE tileGridSize:", TILE_GRID_SIZE)
    print("Label YOLO: dipertahankan tanpa perubahan")
    print("Output:", DEST)


if __name__ == "__main__":
    main()
