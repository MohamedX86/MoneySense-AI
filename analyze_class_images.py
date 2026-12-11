
from pathlib import Path
from collections import Counter
import yaml

# ==========================================
# 1. DATASET CONFIGURATION
# ==========================================

yaml_path = Path(
    "data/processed/eg_currency_detection/data.yaml"
)

if not yaml_path.exists():
    raise FileNotFoundError(
        f"Dataset YAML not found: {yaml_path}"
    )

with open(yaml_path, "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

names = data["names"]

if isinstance(names, dict):
    names = [
        name for _, name in sorted(
            names.items(),
            key=lambda item: int(item[0])
        )
    ]

num_classes = len(names)

root = Path(data.get("path") or yaml_path.parent)

if not root.is_absolute():
    root = yaml_path.parent / root

root = root.resolve()

image_extensions = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

splits = {
    "TRAIN": data.get("train"),
    "VALID": data.get("val", data.get("valid")),
    "TEST": data.get("test")
}

# ==========================================
# 2. ANALYZE EACH DATASET SPLIT
# ==========================================

for split_name, split_path in splits.items():

    print("\n" + "=" * 60)
    print(f"{split_name} ANALYSIS")
    print("=" * 60)

    if not split_path:
        print("Split path is not defined.")
        continue

    image_dir = Path(split_path)

    if not image_dir.is_absolute():
        image_dir = root / image_dir

    image_dir = image_dir.resolve()

    # Correct YOLO directory structure:
    # train/images -> train/labels
    label_dir = image_dir.parent / "labels"

    if not image_dir.exists():
        print(f"IMAGE DIRECTORY NOT FOUND: {image_dir}")
        continue

    images = sorted([
        p for p in image_dir.rglob("*")
        if p.suffix.lower() in image_extensions
    ])

    label_files = (
        list(label_dir.rglob("*.txt"))
        if label_dir.exists()
        else []
    )

    image_counts = Counter()
    object_counts = Counter()

    missing_labels = 0
    orphan_labels = 0
    invalid_lines = 0
    empty_labels = 0

    # ======================================
    # 3. MATCH IMAGES WITH LABELS
    # ======================================

    image_label_paths = {
        p.relative_to(image_dir).with_suffix(".txt").as_posix()
        for p in images
    }

    existing_label_paths = {
        p.relative_to(label_dir).as_posix()
        for p in label_files
    } if label_dir.exists() else set()

    missing_labels = len(
        image_label_paths - existing_label_paths
    )

    orphan_labels = len(
        existing_label_paths - image_label_paths
    )

    # ======================================
    # 4. CHECK ANNOTATIONS
    # ======================================

    for image in images:

        relative_path = image.relative_to(image_dir)
        label_file = (
            label_dir / relative_path.with_suffix(".txt")
        )

        if not label_file.exists():
            continue

        lines = label_file.read_text(
            encoding="utf-8"
        ).splitlines()

        valid_objects = 0

        # Avoid counting the same image more than once
        # for the same class.
        classes_in_image = set()

        for line in lines:

            parts = line.split()

            if len(parts) != 5:
                invalid_lines += 1
                continue

            try:
                class_id = int(parts[0])

                coords = [
                    float(value)
                    for value in parts[1:]
                ]

                if not 0 <= class_id < num_classes:
                    invalid_lines += 1
                    continue

                x, y, w, h = coords

                if not all(
                    0 <= value <= 1
                    for value in coords
                ):
                    invalid_lines += 1
                    continue

                if w <= 0 or h <= 0:
                    invalid_lines += 1
                    continue

                # Count every valid object
                object_counts[class_id] += 1

                # Track classes present in this image
                classes_in_image.add(class_id)

                valid_objects += 1

            except (ValueError, OverflowError):
                invalid_lines += 1

        # Count each class once per image
        for class_id in classes_in_image:
            image_counts[class_id] += 1

        if not lines or valid_objects == 0:
            empty_labels += 1

    # ======================================
    # 5. PRINT SUMMARY
    # ======================================

    print("Image directory:", image_dir)
    print("Label directory:", label_dir)

    print("\nDATASET SUMMARY")
    print("-" * 60)

    print("Total images:", len(images))
    print("Total label files:", len(label_files))
    print("Missing labels:", missing_labels)
    print("Orphan labels:", orphan_labels)
    print("Invalid annotation lines:", invalid_lines)
    print("Empty labels:", empty_labels)

    # ======================================
    # 6. CLASS DISTRIBUTION
    # ======================================

    print("\nCLASS DISTRIBUTION")
    print("-" * 60)

    print(
        f"{'ID':<5}"
        f"{'CLASS NAME':<25}"
        f"{'IMAGES':<12}"
        f"{'OBJECTS'}"
    )

    print("-" * 60)

    for class_id, class_name in enumerate(names):

        print(
            f"{class_id:<5}"
            f"{class_name:<25}"
            f"{image_counts[class_id]:<12}"
            f"{object_counts[class_id]}"
        )

    # ======================================
    # 7. SPLIT STATUS
    # ======================================

    print("\nSPLIT STATUS")

    if missing_labels == 0 and orphan_labels == 0:
        print("Image-label matching: OK")
    else:
        print("Image-label matching: NEEDS REVIEW")

    if invalid_lines == 0:
        print("Annotation format: OK")
    else:
        print("Annotation format: NEEDS REVIEW")

    print("=" * 60)

print("\nDATASET ANALYSIS COMPLETED.")
