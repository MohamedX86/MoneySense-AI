
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import yaml
import math

# ==========================================
# CONFIGURATION
# ==========================================

yaml_path = Path("data/processed/eg_currency_detection/data.yaml")
output_dir = Path("results")

output_dir.mkdir(parents=True, exist_ok=True)

if not yaml_path.exists():
    raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")

with open(yaml_path, "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

root = Path(data.get("path", yaml_path.parent))

if not root.is_absolute():
    root = yaml_path.parent / root

image_extensions = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

splits = {
    "TRAIN": data.get("train"),
    "VALID": data.get("val", data.get("valid")),
    "TEST": data.get("test")
}

empty_samples = []

# ==========================================
# FIND EMPTY LABELS
# ==========================================

for split_name, split_path in splits.items():

    if not split_path:
        continue

    image_dir = Path(split_path)

    if not image_dir.is_absolute():
        image_dir = root / image_dir

    label_dir = image_dir.parent / "labels"

    if not label_dir.exists():
        print(f"Labels directory not found: {label_dir}")
        continue

    image_lookup = {}

    for image in image_dir.rglob("*"):
        if image.suffix.lower() in image_extensions:
            image_lookup[image.stem] = image

    for label in label_dir.rglob("*.txt"):

        content = label.read_text(
            encoding="utf-8"
        ).strip()

        if not content:

            image_path = image_lookup.get(label.stem)

            empty_samples.append({
                "split": split_name,
                "label": label,
                "image": image_path
            })

# ==========================================
# GENERATE CONTACT SHEET
# ==========================================

print("=" * 55)
print("EMPTY LABEL REVIEW")
print("=" * 55)

print("Empty label files:", len(empty_samples))

columns = 4
cell_width = 340
cell_height = 260

rows = max(1, math.ceil(len(empty_samples) / columns))

sheet = Image.new(
    "RGB",
    (columns * cell_width, rows * cell_height),
    "white"
)

draw = ImageDraw.Draw(sheet)

try:
    font = ImageFont.truetype("arial.ttf", 15)
except OSError:
    font = ImageFont.load_default()

for index, sample in enumerate(empty_samples):

    x = (index % columns) * cell_width
    y = (index // columns) * cell_height

    image_path = sample["image"]

    draw.rectangle(
        [x + 3, y + 3, x + cell_width - 3, y + cell_height - 3],
        outline="gray",
        width=2
    )

    if image_path and image_path.exists():

        try:
            img = Image.open(image_path).convert("RGB")

            img.thumbnail((310, 195))

            image_x = x + (cell_width - img.width) // 2
            image_y = y + 8

            sheet.paste(img, (image_x, image_y))

        except Exception as error:
            draw.text(
                (x + 10, y + 20),
                f"Image error: {error}",
                fill="red",
                font=font
            )

    else:
        draw.text(
            (x + 10, y + 30),
            "IMAGE NOT FOUND",
            fill="red",
            font=font
        )

    filename = (
        image_path.name if image_path
        else sample["label"].stem
    )

    draw.text(
        (x + 10, y + 210),
        f"#{index + 1} | {sample['split']}",
        fill="blue",
        font=font
    )

    draw.text(
        (x + 10, y + 232),
        filename[:43],
        fill="black",
        font=font
    )

# ==========================================
# SAVE RESULTS
# ==========================================

contact_sheet_path = output_dir / "empty_labels_review.jpg"

sheet.save(contact_sheet_path, quality=95)

report_path = output_dir / "empty_labels_report.txt"

with open(report_path, "w", encoding="utf-8") as f:

    f.write("EMPTY LABEL FILES REPORT\n")
    f.write("=" * 50 + "\n\n")

    for index, sample in enumerate(empty_samples, 1):

        f.write(f"{index}. Split: {sample['split']}\n")
        f.write(f"Label: {sample['label']}\n")
        f.write(f"Image: {sample['image']}\n\n")

    f.write(f"Total empty labels: {len(empty_samples)}\n")

print("\nCONTACT SHEET SAVED:")
print(contact_sheet_path)

print("\nREPORT SAVED:")
print(report_path)

print("\nREVIEW GENERATION COMPLETED.")
