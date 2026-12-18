#!/usr/bin/env python3
"""Standalone diagnostic CLI for checking yolo_perception runtime dependencies."""

from __future__ import annotations

import importlib
import sys
from typing import Callable, List, Tuple


CheckResult = Tuple[str, str, str]


def _check_python() -> CheckResult:
    """Check Python interpreter version."""
    ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if sys.version_info >= (3, 10):
        return ("Python", "PASS", ver)
    return ("Python", "WARN", f"{ver} (3.10+ recommended)")


def _check_package(name: str, import_name: str | None = None) -> CheckResult:
    """Check if a package can be imported and return its version if available."""
    mod_name = import_name or name
    try:
        mod = importlib.import_module(mod_name)
        ver = getattr(mod, "__version__", "installed")
        return (name, "PASS", str(ver))
    except Exception as exc:
        return (name, "FAIL", f"not available ({exc.__class__.__name__})")


def _check_numpy() -> CheckResult:
    """Check numpy version, warning if >= 2.0 due to ROS 2 Jazzy cv_bridge ABI."""
    try:
        import numpy as np  # type: ignore

        ver = str(getattr(np, "__version__", "unknown"))
        major = int(ver.split(".", maxsplit=1)[0]) if ver[0].isdigit() else 0
        if major >= 2:
            return ("numpy", "WARN", f"{ver} (numpy<2.0 required for cv_bridge compatibility)")
        return ("numpy", "PASS", ver)
    except Exception as exc:
        return ("numpy", "FAIL", f"not available ({exc.__class__.__name__})")


def _check_torch() -> CheckResult:
    """Check PyTorch availability, CUDA support, and GPU device name."""
    try:
        import torch  # type: ignore

        ver = str(getattr(torch, "__version__", "unknown"))
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            return ("torch", "PASS", f"{ver} (CUDA available: {gpu_name})")
        return ("torch", "WARN", f"{ver} (CUDA not available, using CPU)")
    except Exception as exc:
        return ("torch", "FAIL", f"not available ({exc.__class__.__name__})")


def main() -> int:
    """Run all environment checks and print a formatted status report."""
    checks: List[Callable[[], CheckResult]] = [
        _check_python,
        lambda: _check_package("cv2"),
        _check_numpy,
        lambda: _check_package("yaml"),
        lambda: _check_package("ultralytics"),
        _check_torch,
        lambda: _check_package("onnxruntime"),
        lambda: _check_package("rclpy"),
        lambda: _check_package("vision_msgs"),
        lambda: _check_package("cv_bridge"),
    ]

    results: List[CheckResult] = [check() for check in checks]

    print("yolo_perception Environment Check")
    print("=" * 60)
    for name, status, detail in results:
        print(f"[{status:<4}] {name:<14} : {detail}")
    print("=" * 60)

    has_fail = any(status == "FAIL" for _, status, _ in results)
    return 1 if has_fail else 0


if __name__ == "__main__":
    sys.exit(main())
