
from pathlib import Path
import torch
from ultralytics import YOLO

# Dataset configuration
DATA_YAML = Path(
    "data/processed/eg_currency_training/data.yaml"
)

if not DATA_YAML.exists():
    raise FileNotFoundError(DATA_YAML)

# Check GPU
device = 0 if torch.cuda.is_available() else "cpu"

print("GPU Available:", torch.cuda.is_available())
print("Training Device:", device)

if torch.cuda.is_available():
    print("GPU Name:", torch.cuda.get_device_name(0))

# Load pretrained YOLO11 Nano
model = YOLO("yolo11n.pt")

# Start training
results = model.train(
    data=str(DATA_YAML),
    epochs=50,
    imgsz=640,
    batch=8,
    device=device,
    workers=0,
    patience=15,
    pretrained=True,
    project="runs/detect",
    name="moneysense_training",
    exist_ok=True
)

print("\nTRAINING COMPLETED!")
print("Best model:")
print("runs/detect/moneysense_training/weights/best.pt")
