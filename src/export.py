"""Export YOLO26 model to ONNX or TensorRT formats."""

import argparse

from ultralytics import YOLO


def export_model(
    model_name: str = "yolo26s.pt",
    format: str = "onnx",
    imgsz: int = 640,
    simplify: bool = True,
    device: int = 0,
    output_dir: str = "models/exported",
):
    """Export a YOLO26 model to ONNX or TensorRT."""
    model = YOLO(model_name)

    model.export(
        format=format,
        imgsz=imgsz,
        simplify=simplify,
        device=device,
    )


def main():
    parser = argparse.ArgumentParser(description="YOLO26 Model Export")
    parser.add_argument("--model", type=str, default="yolo26s.pt", help="Model path")
    parser.add_argument("--format", type=str, default="onnx", help="Export format (onnx, engine, etc.)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--no-simplify", action="store_true", help="Do not simplify model")
    parser.add_argument("--device", type=int, default=0, help="GPU device index")
    parser.add_argument("--output-dir", type=str, default="models/exported", help="Output directory")
    args = parser.parse_args()

    export_model(
        model_name=args.model,
        format=args.format,
        imgsz=args.imgsz,
        simplify=not args.no_simplify,
        device=args.device,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()