
from pathlib import Path
import shutil

base = Path("data/processed/eg_currency_detection")

for split in ["train", "valid"]:
    image_dir = base / split / "images"
    label_dir = base / split / "labels"

    review_dir = Path("data/annotation_review") / split / "images"
    review_dir.mkdir(parents=True, exist_ok=True)

    copied = 0

    for label in label_dir.glob("*.txt"):
        if label.read_text(encoding="utf-8").strip():
            continue

        image = next(
            (image_dir / f"{label.stem}{ext}"
             for ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
             if (image_dir / f"{label.stem}{ext}").exists()),
            None
        )

        if image:
            shutil.copy2(image, review_dir / image.name)
            copied += 1

    print(f"{split.upper()}: {copied} images copied")

print("Review preparation completed.")
