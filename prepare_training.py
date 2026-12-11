
from pathlib import Path
import shutil
import math
import yaml

source = Path(
    "data/processed/eg_currency_detection"
).resolve()

target = Path(
    "data/processed/eg_currency_training"
).resolve()

with open(source / "data.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

names = config["names"]

if isinstance(names, dict):
    names = [names[i] for i in sorted(names)]

if target.exists():
    raise FileExistsError(
        "Training dataset already exists."
    )

extensions = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

for split in ["train", "valid", "test"]:

    images = source / split / "images"
    labels = source / split / "labels"

    out_images = target / split / "images"
    out_labels = target / split / "labels"

    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    copied = 0
    excluded = 0

    for image in sorted(images.iterdir()):

        if image.suffix.lower() not in extensions:
            continue

        label = labels / f"{image.stem}.txt"

        if not label.exists():
            raise FileNotFoundError(label)

        content = label.read_text(
            encoding="utf-8-sig"
        ).strip()

        if not content:
            excluded += 1
            continue

        cleaned = []

        for line in content.splitlines():

            parts = line.split()

            if len(parts) != 5:
                raise ValueError(f"Invalid label: {label}")

            class_value = float(parts[0])
            coords = list(map(float, parts[1:]))

            if (
                not class_value.is_integer()
                or not 0 <= class_value < len(names)
                or not all(
                    math.isfinite(v) and 0 <= v <= 1
                    for v in coords
                )
                or coords[2] <= 0
                or coords[3] <= 0
            ):
                raise ValueError(f"Invalid label: {label}")

            class_id = int(class_value)

            cleaned.append(
                str(class_id) + " " + " ".join(parts[1:])
            )

        shutil.copy2(
            image,
            out_images / image.name
        )

        (out_labels / label.name).write_text(
            "\n".join(cleaned) + "\n",
            encoding="utf-8"
        )

        copied += 1

    print(
        f"{split.upper()}: "
        f"{copied} ready, "
        f"{excluded} excluded"
    )

new_config = {
    "path": target.as_posix(),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": len(names),
    "names": names
}

with open(
    target / "data.yaml", "w", encoding="utf-8"
) as f:
    yaml.safe_dump(
        new_config,
        f,
        sort_keys=False
    )

print("\nTRAINING DATASET READY")
print(target / "data.yaml")
