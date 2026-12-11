
from pathlib import Path
from collections import Counter
import math
import yaml

# ==========================================
# CONFIGURATION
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
    names = [names[i] for i in sorted(names)]

num_classes = len(names)

root = Path(data.get("path", yaml_path.parent))

if not root.is_absolute():
    root = yaml_path.parent / root

image_extensions = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

splits = {
    "TRAIN": data.get("train"),
    "VALID": data.get("val", data.get("valid")),
    "TEST": data.get("test"),
}

total_invalid = 0
total_empty = 0

# ==========================================
# DATASET DIAGNOSTICS
# ==========================================

for split, split_path in splits.items():

    if not split_path:
        print(f"\n{split}: NOT DEFINED")
        continue

    image_dir = Path(split_path)

    if not image_dir.is_absolute():
        image_dir = root / image_dir

    label_dir = image_dir.parent / "labels"

    if not image_dir.exists():
        print(f"\n{split}: IMAGE DIRECTORY NOT FOUND")
        print(image_dir)
        continue

    print("\n" + "=" * 65)
    print(f"{split} ANNOTATION DIAGNOSTICS")
    print("=" * 65)

    images = [
        p for p in image_dir.rglob("*")
        if p.suffix.lower() in image_extensions
    ]

    reasons = Counter()
    class_objects = Counter()
    class_images = Counter()

    empty_files = []
    invalid_samples = []

    missing_labels = 0
    orphan_labels = 0
    valid_lines = 0
    invalid_lines = 0

    image_stems = {p.stem for p in images}

    label_files = (
        list(label_dir.rglob("*.txt"))
        if label_dir.exists()
        else []
    )

    label_stems = {p.stem for p in label_files}

    missing_labels = len(image_stems - label_stems)
    orphan_labels = len(label_stems - image_stems)

    # ======================================
    # CHECK EACH IMAGE AND LABEL
    # ======================================

    for image in images:

        label = label_dir / f"{image.stem}.txt"

        if not label.exists():
            continue

        lines = [
            line.strip()
            for line in label.read_text(
                encoding="utf-8-sig"
            ).splitlines()
            if line.strip()
        ]

        if not lines:
            empty_files.append(str(label))
            continue

        for line_no, line in enumerate(lines, 1):

            parts = line.split()
            reason = None
            class_id = None

            if len(parts) != 5:

                reason = "Wrong number of values"

            else:

                try:
                    # Accept 9 or 9.0, but reject 9.5
                    class_value = float(parts[0])

                    if not math.isfinite(class_value):
                        reason = "Non-finite class ID"

                    elif not class_value.is_integer():
                        reason = "Non-integer class ID"

                    else:
                        class_id = int(class_value)

                    coords = [
                        float(value)
                        for value in parts[1:]
                    ]

                    if reason is None:

                        if not 0 <= class_id < num_classes:
                            reason = "Invalid class ID"

                        elif not all(
                            math.isfinite(v) for v in coords
                        ):
                            reason = "Non-finite coordinates"

                        elif not all(
                            0 <= v <= 1 for v in coords
                        ):
                            reason = "Coordinates outside [0,1]"

                        else:
                            x, y, w, h = coords

                            if w <= 0 or h <= 0:
                                reason = "Zero or negative box size"

                except ValueError:
                    reason = "Non-numeric annotation"

            # ==================================
            # RECORD RESULTS
            # ==================================

            if reason:

                invalid_lines += 1
                reasons[reason] += 1

                if len(invalid_samples) < 40:
                    invalid_samples.append(
                        (
                            label.name,
                            line_no,
                            reason,
                            line
                        )
                    )

            else:

                valid_lines += 1
                class_objects[class_id] += 1
                class_images[class_id] += 1

    # ======================================
    # SPLIT REPORT
    # ======================================

    total_invalid += invalid_lines
    total_empty += len(empty_files)

    print("\nDATASET SUMMARY")
    print("-" * 65)

    print("Image directory:", image_dir)
    print("Label directory:", label_dir)

    print("\nTotal images:", len(images))
    print("Total label files:", len(label_files))
    print("Missing labels:", missing_labels)
    print("Orphan labels:", orphan_labels)
    print("Valid annotation lines:", valid_lines)
    print("Invalid annotation lines:", invalid_lines)
    print("Truly empty label files:", len(empty_files))

    print("\nINVALID ANNOTATION BREAKDOWN")
    print("-" * 65)

    if reasons:
        for reason, count in reasons.most_common():
            print(f"{reason}: {count}")
    else:
        print("No invalid annotations found.")

    print("\nCLASS DISTRIBUTION")
    print("-" * 65)

    print(
        f"{'ID':<6}"
        f"{'CLASS NAME':<25}"
        f"{'IMAGES':<12}"
        f"{'OBJECTS'}"
    )

    for class_id, class_name in enumerate(names):

        print(
            f"{class_id:<6}"
            f"{class_name:<25}"
            f"{class_images[class_id]:<12}"
            f"{class_objects[class_id]}"
        )

    # ======================================
    # INVALID SAMPLES
    # ======================================

    print("\nFIRST INVALID ANNOTATIONS")
    print("-" * 65)

    if invalid_samples:

        for filename, line_no, reason, content in invalid_samples:

            print(f"\nFile: {filename}")
            print(f"Line: {line_no}")
            print(f"Reason: {reason}")
            print(f"Content: {content}")

    else:
        print("No invalid samples.")

    # ======================================
    # EMPTY LABEL FILES
    # ======================================

    print("\nFIRST EMPTY LABEL FILES")
    print("-" * 65)

    if empty_files:

        for filename in empty_files[:15]:
            print(filename)

    else:
        print("No empty label files.")

    # ======================================
    # SPLIT STATUS
    # ======================================

    print("\nSPLIT STATUS")
    print("-" * 65)

    if missing_labels == 0 and orphan_labels == 0:
        print("Image-label matching: OK")
    else:
        print("Image-label matching: NEEDS REVIEW")

    if invalid_lines == 0:
        print("Annotation format: OK")
    else:
        print("Annotation format: NEEDS REVIEW")

# ==========================================
# FINAL REPORT
# ==========================================

print("\n" + "=" * 65)
print("FINAL DATASET DIAGNOSTICS")
print("=" * 65)

print("Total invalid annotation lines:", total_invalid)
print("Total truly empty label files:", total_empty)

if total_invalid == 0:
    print("Annotation validation: PASSED")
else:
    print("Annotation validation: NEEDS REVIEW")

print("\nDIAGNOSTICS COMPLETED.")
