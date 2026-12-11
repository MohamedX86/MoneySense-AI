
from pathlib import Path
import torch
from ultralytics import YOLO


def main():

    DATA_YAML = Path(
        "data/processed/eg_currency_training/data.yaml"
    )

    MODEL_PATH = Path(
        "runs/detect/runs/detect/moneysense_training/weights/best.pt"
    )

    if not DATA_YAML.exists():
        raise FileNotFoundError(DATA_YAML)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    device = 0 if torch.cuda.is_available() else "cpu"

    print("Loading trained YOLO11n model...")
    print("Evaluation device:", device)

    model = YOLO(str(MODEL_PATH))

    print("\nEvaluating on TEST dataset...")

    results = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=640,
        batch=8,
        device=device,
        workers=0,
        plots=True,
        save_json=True,
        project="runs/evaluation",
        name="test_results"
    )

    print("\n" + "=" * 45)
    print("FINAL TEST RESULTS")
    print("=" * 45)

    print(f"Precision: {results.box.mp:.4f}")
    print(f"Recall:    {results.box.mr:.4f}")
    print(f"mAP50:     {results.box.map50:.4f}")
    print(f"mAP50-95:  {results.box.map:.4f}")

    print("\nTEST EVALUATION COMPLETED!")


if __name__ == "__main__":
    main()
