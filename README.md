# YOLO26 Computer Vision

Computer vision project using YOLO26 for object detection on video.

![Screenshot](screenshot.jpg)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Start — Run Inference on a Video

Place your video in `data/videos/`, then:

```bash
python src/infer.py --source data/videos/your_video.mp4
```

A window displays the annotated video in real-time. Detections are printed to the console. No files are saved.

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--source` | (required) | Path to video or image |
| `--model` | `yolo26s.pt` | Model name or path |
| `--imgsz` | `640` | Inference image size |
| `--conf` | `0.25` | Confidence threshold |
| `--iou` | `0.7` | NMS IoU threshold |
| `--device` | `0` | GPU device index |
| `--no-half` | `false` | Disable FP16 half-precision |
| `--no-show` | `false` | Do not display results |
| `--no-print` | `false` | Do not print detections to console |
| `--save` | `false` | Save output video |

## Config Files

Defaults are loaded from `configs/` and overridden by CLI flags:

```bash
# Use config defaults
python src/infer.py --source data/videos/your_video.mp4

# Override a config value
python src/infer.py --source data/videos/your_video.mp4 --conf 0.5 --imgsz 1024
```

## Project Structure

```
data/videos/        — input videos for inference
models/pretrained/  — downloaded .pt models (auto-downloaded on first run)
src/infer.py        — video inference script
src/train.py        — training script
src/stream.py       — live camera / RTSP streaming
src/export.py       — model export (ONNX, TensorRT)
configs/            — training and inference config overrides
requirements.txt    — Python dependencies
```

## Hardware

- NVIDIA GPU with CUDA support (RTX 3090 recommended)
- 16+ GB system RAM
