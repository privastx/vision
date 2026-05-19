"""Video inference script for YOLO26 object detection."""

import argparse
from pathlib import Path

import yaml

from ultralytics import YOLO


CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "infer.yaml"


def load_config(path: Path) -> dict:
    """Load YAML config file, return empty dict if missing."""
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def run_inference(
    source: str,
    model_name: str = "yolo26s.pt",
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.7,
    device: int = 0,
    half: bool = True,
    save: bool = False,
    show: bool = True,
    print_detections: bool = True,
):
    """Run YOLO26 inference on a video or image."""
    model = YOLO(model_name)

    results = model(
        source,
        save=save,
        show=show,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        half=half,
        progress=True,
    )

    if print_detections:
        class_names = model.model.names

        for result in model(source, stream=True, device=device, conf=conf):
            r = result[0]
            frame_detections = []

            for box in r.boxes:
                cls = int(box.cls[0])
                conf_score = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                label = class_names.get(cls, f"class_{cls}")
                frame_detections.append(f"{label} {conf_score:.2f} ({x1},{y1},{x2},{y2})")

            if frame_detections:
                print(f"Frame: {', '.join(frame_detections)}")

    return results


def main():
    config = load_config(CONFIG_PATH)

    parser = argparse.ArgumentParser(description="YOLO26 Video Inference")
    parser.add_argument("--source", type=str, required=True, help="Path to video or image")
    parser.add_argument("--model", type=str, default=config.get("model", "yolo26s.pt"), help="Model name or path")
    parser.add_argument("--imgsz", type=int, default=config.get("imgsz", 640), help="Inference image size")
    parser.add_argument("--conf", type=float, default=config.get("conf", 0.25), help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=config.get("iou", 0.7), help="NMS IoU threshold")
    parser.add_argument("--device", type=int, default=config.get("device", 0), help="GPU device index")
    parser.add_argument("--no-half", action="store_true", help="Disable FP16 half-precision")
    parser.add_argument("--no-show", action="store_true", help="Do not display results")
    parser.add_argument("--no-print", action="store_true", help="Do not print detections to console")
    parser.add_argument("--save", action="store_true", help="Save output video")
    args = parser.parse_args()

    run_inference(
        source=args.source,
        model_name=args.model,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        half=not args.no_half,
        save=args.save,
        show=not args.no_show,
        print_detections=not args.no_print,
    )


if __name__ == "__main__":
    main()