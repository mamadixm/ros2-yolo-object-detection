#!/usr/bin/env python3
"""Headless latency and FPS benchmark for YoloDetector."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
import yaml

# Allow running directly without installing the ROS 2 package
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

from yolo_perception.detector import YoloDetector


_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Benchmark YoloDetector inference and end-to-end FPS."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="src/yolo_perception/config/params.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model path override (.pt, .onnx, .engine).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Optional image or video path (defaults to synthetic 640x480 frame).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Number of warmup iterations before timing (default: 5).",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=50,
        help="Number of timed iterations (default: 50).",
    )
    return parser.parse_args()


def _load_detector(config_path: str, model_override: str | None) -> YoloDetector:
    """Instantiate YoloDetector from YAML with optional model override."""
    if model_override is None:
        return YoloDetector.from_yaml(config_path, warmup=True)

    with open(config_path, "r", encoding="utf-8") as fh:
        config: dict[str, Any] = yaml.safe_load(fh) or {}
    config.setdefault("model", {})["path"] = model_override
    return YoloDetector(config=config, warmup=True)


def _load_frame(source: str | None) -> np.ndarray:
    """Load an image/first video frame or generate a synthetic 640x480 BGR frame."""
    if source is None:
        rng = np.random.default_rng(42)
        return rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)

    path = Path(source)
    if path.suffix.lower() in _IMAGE_EXTENSIONS:
        frame = cv2.imread(str(path))
        if frame is None:
            raise RuntimeError(f"Failed to read image '{path}'.")
        return frame

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open video '{path}'.")
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read first frame from video '{path}'.")
    return frame


def main() -> int:
    """Run warmup and timed benchmark iterations, then print latency summary."""
    args = _parse_args()
    if args.iters < 1:
        print("Error: --iters must be >= 1.", file=sys.stderr)
        return 1

    try:
        frame = _load_frame(args.source)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    detector = _load_detector(args.config, args.model)
    # Disable temporal debouncer during benchmark for pure per-frame latency measurement
    detector.debouncer.enabled = False

    for _ in range(max(0, args.warmup)):
        detector.process(frame, draw_debug=False)

    infer_times_ms: list[float] = []
    e2e_times_ms: list[float] = []

    for _ in range(args.iters):
        t0 = time.perf_counter()
        _, _, infer_ms = detector.process(frame, draw_debug=False)
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        infer_times_ms.append(infer_ms)
        e2e_times_ms.append(e2e_ms)

    infer_arr = np.asarray(infer_times_ms, dtype=np.float64)
    e2e_arr = np.asarray(e2e_times_ms, dtype=np.float64)
    e2e_mean = float(np.mean(e2e_arr))
    effective_fps = 1000.0 / e2e_mean if e2e_mean > 0.0 else 0.0

    print("yolo_perception Benchmark")
    print("=" * 56)
    print(f"Model            : {detector.model_path}")
    print(f"Device           : {detector.device} (half={detector.half})")
    print(f"Image Size       : imgsz={detector.imgsz}, frame={frame.shape[1]}x{frame.shape[0]}")
    print(f"Iterations       : warmup={max(0, args.warmup)}, iters={args.iters}")
    print(f"Inference Mean   : {float(np.mean(infer_arr)):.2f} ms")
    print(
        f"End-to-End (ms)  : mean={e2e_mean:.2f} | min={float(np.min(e2e_arr)):.2f} | "
        f"p95={float(np.percentile(e2e_arr, 95)):.2f} | max={float(np.max(e2e_arr)):.2f}"
    )
    print(f"Effective FPS    : {effective_fps:.2f} FPS")
    print("=" * 56)
    return 0


if __name__ == "__main__":
    sys.exit(main())
