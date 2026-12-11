
from pathlib import Path
from collections import Counter

root = Path("data/processed/eg_currency_detection")
splits = ["train", "valid", "test"]

for split in splits:
    image_dir = root / split / "images"
    label_dir = root / split / "labels"

    images = [
        p for p in image_dir.rglob("*")
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
    ]

    labels = list(label_dir.rglob("*.txt"))
    counts = Counter()
    missing = []
    invalid = []

    for img in images:
        label = label_dir / (img.stem + ".txt")

        if not label.exists():
            missing.append(img.name)
            continue

        for line in label.read_text(
            encoding="utf-8"
        ).splitlines():
            parts = line.split()

            if not parts:
                continue

            try:
                class_id = int(float(parts[0]))
                if not 0 <= class_id < 13:
                    invalid.append((img.name, class_id))
                else:
                    counts[class_id] += 1
            except ValueError:
                invalid.append((img.name, line))

    image_stems = {p.stem for p in images}
    orphan_labels = [
        p.name for p in labels if p.stem not in image_stems
    ]

    print(f"\n===== {split.upper()} =====")
    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Missing labels:", len(missing))
    print("Orphan labels:", len(orphan_labels))
    print("Invalid labels:", len(invalid))
    print("Class distribution:")

    for i in range(13):
        print(f"Class {i}: {counts[i]}")
