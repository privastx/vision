"""Live camera or RTSP stream inference with YOLO26."""

import argparse

from ultralytics import YOLO


def stream(
    source: str = "0",
    model_name: str = "yolo26s.pt",
    imgsz: int = 640,
    conf: float = 0.25,
    device: int = 0,
    half: bool = True,
):
    """Run YOLO26 inference on a live camera or RTSP stream."""
    model = YOLO(model_name)

    model.stream(source)


def main():
    parser = argparse.ArgumentParser(description="YOLO26 Live Stream Inference")
    parser.add_argument("--source", type=str, default="0", help="Camera index or RTSP URL")
    parser.add_argument("--model", type=str, default="yolo26s.pt", help="Model name or path")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--device", type=int, default=0, help="GPU device index")
    parser.add_argument("--no-half", action="store_true", help="Disable FP16")
    args = parser.parse_args()

    stream(
        source=args.source,
        model_name=args.model,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        half=not args.no_half,
    )


if __name__ == "__main__":
    main()