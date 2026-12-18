#!/usr/bin/env python3
"""Headless CLI smoke test for YoloDetector on a single image."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import cv2
import yaml

# Allow running directly without installing the ROS 2 package
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

from yolo_perception.detector import DetectionResult, YoloDetector


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run headless YoloDetector smoke test on an image."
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
        "--save",
        type=str,
        default=None,
        help="Optional output path to save annotated debug image.",
    )
    parser.add_argument(
        "image",
        type=str,
        help="Path to input image file.",
    )
    return parser.parse_args()


def _load_config(config_path: str, model_override: str | None) -> dict[str, Any]:
    """Load YAML config and apply optional model override."""
    with open(config_path, "r", encoding="utf-8") as fh:
        config: dict[str, Any] = yaml.safe_load(fh) or {}
    if model_override is not None:
        config.setdefault("model", {})["path"] = model_override
    return config


def main() -> int:
    """Run smoke test and print detection results."""
    args = _parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        print(f"Error: failed to read image '{args.image}'", file=sys.stderr)
        return 1

    if args.model is None:
        detector = YoloDetector.from_yaml(args.config)
    else:
        config = _load_config(args.config, args.model)
        detector = YoloDetector(config)

    iterations = detector.debouncer.min_hits if detector.debouncer.enabled else 1
    detections: list[DetectionResult] = []
    debug_frame = None
    inference_ms = 0.0

    for idx in range(iterations):
        draw_debug = bool(args.save) and (idx == iterations - 1)
        detections, debug_frame, inference_ms = detector.process(frame, draw_debug=draw_debug)

    print(f"Model   : {detector.model_path}")
    print(f"Device  : {detector.device} (half={detector.half})")
    print(f"Infer   : {inference_ms:.2f} ms (passes={iterations})")
    print(f"Objects : {len(detections)}")
    for det in detections:
        print(
            f"  - label={det.label}, class_id={det.class_id}, "
            f"confidence={det.confidence:.4f}, bbox={det.bbox}"
        )

    if args.save and debug_frame is not None:
        save_path = Path(args.save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(save_path), debug_frame):
            print(f"Error: failed to write debug image '{save_path}'", file=sys.stderr)
            return 1
        print(f"Saved   : {save_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
