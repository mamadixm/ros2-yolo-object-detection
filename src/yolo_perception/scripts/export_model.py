#!/usr/bin/env python3
"""Export a YOLO .pt model to static ONNX for Jetson Nano TensorRT deployment."""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
import sys
from typing import Any


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Export YOLO .pt weights to static ONNX."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to input .pt model weights.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=416,
        help="Square input image size for static ONNX export (default: 416).",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=12,
        help="ONNX opset version (default: 12).",
    )
    parser.add_argument(
        "--simplify",
        action="store_true",
        default=False,
        help="Run ONNX graph simplification (requires onnxslim).",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        default=False,
        help="Enable FP16 export when supported on CUDA.",
    )
    return parser.parse_args()


def _build_export_kwargs(
    model: Any,
    imgsz: int,
    opset: int,
    simplify: bool,
    half: bool,
) -> dict[str, Any]:
    """Inspect YOLO.export signature and Ultralytics config for supported arguments."""
    sig = inspect.signature(model.export)
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )

    supported_keys: set[str] = set(sig.parameters.keys())
    if accepts_kwargs:
        try:
            from ultralytics.cfg import DEFAULT_CFG_DICT

            supported_keys.update(DEFAULT_CFG_DICT.keys())
        except Exception:
            pass

    candidates: dict[str, Any] = {
        "format": "onnx",
        "imgsz": imgsz,
        "opset": opset,
        "simplify": simplify,
        "dynamic": False,
    }

    if half:
        # Prefer unified 'quantize' scheme on newer Ultralytics to avoid deprecation warnings
        if "quantize" in supported_keys:
            candidates["quantize"] = 16
        elif "half" in supported_keys:
            candidates["half"] = True

    return {k: v for k, v in candidates.items() if k in supported_keys}


def main() -> int:
    """Export .pt model to static ONNX and print Jetson Nano trtexec command."""
    args = _parse_args()
    model_path = Path(args.model)
    if not model_path.is_file():
        print(f"Error: model file not found: {model_path}", file=sys.stderr)
        return 1

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        print(f"Error: ultralytics is not installed ({exc}).", file=sys.stderr)
        return 1

    model = YOLO(str(model_path), task="detect")
    export_kwargs = _build_export_kwargs(
        model=model,
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=args.simplify,
        half=args.half,
    )

    try:
        exported_path_str = model.export(**export_kwargs)
    except (ImportError, ModuleNotFoundError) as exc:
        print(
            f"Error: missing optional export dependency ({exc}).\n"
            "Install required ONNX packages with:\n"
            "  pip install onnx onnxslim",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        msg = str(exc)
        if "onnx" in msg.lower():
            print(
                f"Error during ONNX export: {exc}\n"
                "Ensure ONNX export dependencies are installed:\n"
                "  pip install onnx onnxslim",
                file=sys.stderr,
            )
            return 1
        print(f"Error during export: {exc}", file=sys.stderr)
        return 1

    onnx_path = Path(str(exported_path_str))
    engine_path = onnx_path.with_suffix(".engine")

    print(f"Exported ONNX : {onnx_path}")
    print("\nSuggested Jetson Nano TensorRT FP16 conversion command:")
    print(
        f"  trtexec --onnx={onnx_path} --saveEngine={engine_path} --fp16"
    )
    print(
        "Note: verify memory pool / workspace flags with `trtexec --help` "
        "on your target JetPack version."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
