"""Training script for YOLO26."""

import argparse
from pathlib import Path

import yaml

from ultralytics import YOLO


CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "train.yaml"


def load_config(path: Path) -> dict:
    """Load YAML config file, return empty dict if missing."""
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def train(
    model: str = "yolo26s.pt",
    data: str = "data/datasets/dataset.yaml",
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    device: int = 0,
    half: bool = True,
    project: str = "runs/train",
    name: str = "exp",
    cache: str = "disk",
):
    """Train a YOLO26 model."""
    model = YOLO(model)

    model.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        half=half,
        cache=cache,
        project=project,
        name=name,
        progress=True,
    )


def main():
    config = load_config(CONFIG_PATH)

    parser = argparse.ArgumentParser(description="YOLO26 Training")
    parser.add_argument("--model", type=str, default=config.get("model", "yolo26s.pt"), help="Model to train")
    parser.add_argument("--data", type=str, default=config.get("data", "data/datasets/dataset.yaml"), help="Dataset YAML path")
    parser.add_argument("--epochs", type=int, default=config.get("epochs", 100), help="Number of epochs")
    parser.add_argument("--imgsz", type=int, default=config.get("imgsz", 640), help="Training image size")
    parser.add_argument("--batch", type=int, default=config.get("batch", 16), help="Batch size")
    parser.add_argument("--device", type=int, default=config.get("device", 0), help="GPU device index")
    parser.add_argument("--no-half", action="store_true", help="Disable FP16")
    parser.add_argument("--project", type=str, default=config.get("project", "runs/train"), help="Output project directory")
    parser.add_argument("--name", type=str, default=config.get("name", "exp"), help="Experiment name")
    args = parser.parse_args()

    train(
        model=args.model,
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        half=not args.no_half,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()