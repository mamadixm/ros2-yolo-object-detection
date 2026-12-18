"""Pure Python/OpenCV/Ultralytics YOLO object detector without ROS dependencies."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Mapping, Optional

import cv2
import numpy as np
from ultralytics import YOLO
import yaml


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Single object detection in full-frame pixel coordinates."""

    label: str
    class_id: int
    confidence: float
    bbox: tuple[int, int, int, int]  # (x, y, w, h)


class TemporalDebouncer:
    """Sliding-window label presence filter to suppress single-frame jitter."""

    def __init__(self, enabled: bool = True, window_size: int = 5, min_hits: int = 3) -> None:
        self.enabled: bool = bool(enabled)
        self.window_size: int = max(1, int(window_size))
        self.min_hits: int = max(1, min(int(min_hits), self.window_size))
        self._history: deque[set[str]] = deque(maxlen=self.window_size)

    def reset(self) -> None:
        """Clear accumulated frame history."""
        self._history.clear()

    def filter(self, detections: list[DetectionResult]) -> list[DetectionResult]:
        """Record current frame labels and emit detections meeting min_hits."""
        if not self.enabled:
            return detections

        present_labels = {det.label for det in detections}
        self._history.append(present_labels)

        hit_counts: Counter[str] = Counter()
        for frame_labels in self._history:
            hit_counts.update(frame_labels)

        return [det for det in detections if hit_counts[det.label] >= self.min_hits]


def _resolve_device(device: str | int) -> int | str:
    """Resolve 'auto' to GPU index 0 when CUDA is available, else 'cpu'."""
    if isinstance(device, str) and device.strip().lower() == "auto":
        try:
            import torch  # type: ignore

            return 0 if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    if isinstance(device, str):
        stripped = device.strip()
        if stripped.isdigit():
            return int(stripped)
        return stripped

    return device


def _is_cuda_device(device: int | str) -> bool:
    """Return True if the resolved device targets an available CUDA GPU."""
    if isinstance(device, str) and device.lower() == "cpu":
        return False
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _clamp_ratio_pair(ratios: Any, default: tuple[float, float]) -> tuple[float, float]:
    """Clamp a two-element ratio sequence to [0.0, 1.0] with low < high."""
    if not isinstance(ratios, (list, tuple)) or len(ratios) != 2:
        return default
    low = max(0.0, min(1.0, float(ratios[0])))
    high = max(0.0, min(1.0, float(ratios[1])))
    if low >= high:
        return default
    return (low, high)


class YoloDetector:
    """Configurable YOLO detector supporting .pt, .onnx, and .engine models."""

    def __init__(self, config: Mapping[str, Any], warmup: bool = True) -> None:
        model_cfg = config.get("model", {})
        filter_cfg = config.get("class_filter", {})
        roi_cfg = config.get("roi", {})
        debounce_cfg = config.get("debounce", {})

        # Model configuration
        self.model_path: str = str(model_cfg.get("path", "yolov8n.pt"))
        self.imgsz: int = int(model_cfg.get("imgsz", 416))
        self.device: int | str = _resolve_device(model_cfg.get("device", "auto"))
        requested_half: bool = bool(model_cfg.get("half", True))
        self.conf_threshold: float = float(model_cfg.get("conf_threshold", 0.45))
        self.iou_threshold: float = float(model_cfg.get("iou_threshold", 0.45))
        self.max_det: int = int(model_cfg.get("max_det", 20))

        # FP16 safety guard: enable only on CUDA and never for .onnx models
        is_onnx = Path(self.model_path).suffix.lower() == ".onnx"
        self.half: bool = requested_half and _is_cuda_device(self.device) and not is_onnx

        # Class filtering and per-class confidence thresholds
        self.class_filter_enabled: bool = bool(filter_cfg.get("enabled", False))
        self.whitelist: set[str] = {str(c) for c in filter_cfg.get("whitelist", [])}
        self.per_class_conf: dict[str, float] = {
            str(k): float(v) for k, v in filter_cfg.get("per_class_conf", {}).items()
        }
        self.base_conf: float = (
            min([self.conf_threshold, *self.per_class_conf.values()])
            if self.per_class_conf
            else self.conf_threshold
        )

        # ROI cropping configuration
        self.roi_enabled: bool = bool(roi_cfg.get("enabled", True))
        self.x_ratio: tuple[float, float] = _clamp_ratio_pair(
            roi_cfg.get("x_ratio"), (0.0, 1.0)
        )
        self.y_ratio: tuple[float, float] = _clamp_ratio_pair(
            roi_cfg.get("y_ratio"), (0.10, 0.90)
        )

        # Temporal debounce configuration
        self.debouncer = TemporalDebouncer(
            enabled=bool(debounce_cfg.get("enabled", True)),
            window_size=int(debounce_cfg.get("window_size", 5)),
            min_hits=int(debounce_cfg.get("min_hits", 3)),
        )

        # Explicit task="detect" supports .pt, .onnx, and TensorRT .engine files
        self.model: YOLO = YOLO(self.model_path, task="detect")

        if warmup:
            self._warmup()

    @classmethod
    def from_yaml(cls, config_path: str, warmup: bool = True) -> YoloDetector:
        """Instantiate YoloDetector from a YAML configuration file."""
        with open(config_path, "r", encoding="utf-8") as fh:
            config = yaml.safe_load(fh) or {}
        return cls(config=config, warmup=warmup)

    def _predict_kwargs(self, source: Any) -> dict[str, Any]:
        """Build Ultralytics predict() keyword arguments without deprecated flags."""
        kwargs: dict[str, Any] = {
            "source": source,
            "imgsz": self.imgsz,
            "conf": self.base_conf,
            "iou": self.iou_threshold,
            "max_det": self.max_det,
            "device": self.device,
            "verbose": False,
        }
        if self.half:
            kwargs["quantize"] = 16
        return kwargs

    def _warmup(self) -> None:
        """Run a dummy zero-frame inference to eliminate first-frame latency spike."""
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.model.predict(**self._predict_kwargs(dummy))

    def _compute_roi_bounds(self, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
        """Compute clamped pixel ROI coordinates (x1, y1, x2, y2)."""
        if not self.roi_enabled:
            return (0, 0, frame_w, frame_h)

        x1 = max(0, min(frame_w - 1, int(round(self.x_ratio[0] * frame_w))))
        x2 = max(x1 + 1, min(frame_w, int(round(self.x_ratio[1] * frame_w))))
        y1 = max(0, min(frame_h - 1, int(round(self.y_ratio[0] * frame_h))))
        y2 = max(y1 + 1, min(frame_h, int(round(self.y_ratio[1] * frame_h))))
        return (x1, y1, x2, y2)

    @staticmethod
    def _resolve_label(names: Any, class_id: int) -> str:
        """Resolve class name from model names mapping or sequence."""
        if isinstance(names, Mapping):
            return str(names.get(class_id, class_id))
        if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
            return str(names[class_id])
        return str(class_id)

    def _draw_annotations(
        self,
        debug_frame: np.ndarray,
        detections: list[DetectionResult],
        roi_bounds: tuple[int, int, int, int],
        inference_ms: float,
    ) -> None:
        """Draw ROI boundary, detection boxes, labels, and inference timing in-place."""
        if self.roi_enabled:
            rx1, ry1, rx2, ry2 = roi_bounds
            cv2.rectangle(debug_frame, (rx1, ry1), (rx2, ry2), (255, 200, 0), 2)

        for det in detections:
            x, y, w, h = det.bbox
            cv2.rectangle(debug_frame, (x, y), (x + w, y + h), (0, 220, 0), 2)
            text = f"{det.label} {det.confidence:.2f}"
            text_y = max(18, y - 6)
            cv2.putText(
                debug_frame,
                text,
                (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 0),
                2,
                cv2.LINE_AA,
            )

        cv2.putText(
            debug_frame,
            f"Inference: {inference_ms:.1f} ms",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    def process(
        self, frame: np.ndarray, draw_debug: bool = False
    ) -> tuple[list[DetectionResult], Optional[np.ndarray], float]:
        """Run detection, filtering, and debouncing on a BGR image frame."""
        if frame is None or frame.size == 0 or frame.ndim < 2:
            raise ValueError("Input frame must be a non-empty image array.")

        frame_h, frame_w = frame.shape[:2]
        roi_x1, roi_y1, roi_x2, roi_y2 = self._compute_roi_bounds(frame_w, frame_h)

        # Slice view directly without copying for inference
        roi_view = frame[roi_y1:roi_y2, roi_x1:roi_x2] if self.roi_enabled else frame

        t_start = time.perf_counter()
        results = self.model.predict(**self._predict_kwargs(roi_view))
        inference_ms = (time.perf_counter() - t_start) * 1000.0

        raw_detections: list[DetectionResult] = []
        if results:
            result = results[0]
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                xyxy_list = boxes.xyxy.cpu().numpy()
                conf_list = boxes.conf.cpu().numpy()
                cls_list = boxes.cls.cpu().numpy()

                for xyxy, conf_val, cls_val in zip(xyxy_list, conf_list, cls_list):
                    class_id = int(cls_val)
                    confidence = float(conf_val)
                    label = self._resolve_label(result.names, class_id)

                    if self.class_filter_enabled and self.whitelist:
                        if label not in self.whitelist:
                            continue

                    threshold = self.per_class_conf.get(label, self.conf_threshold)
                    if confidence < threshold:
                        continue

                    # Map ROI coordinates back to full-frame pixels clamped to image bounds
                    fx1 = max(0, min(frame_w, int(round(float(xyxy[0]) + roi_x1))))
                    fy1 = max(0, min(frame_h, int(round(float(xyxy[1]) + roi_y1))))
                    fx2 = max(0, min(frame_w, int(round(float(xyxy[2]) + roi_x1))))
                    fy2 = max(0, min(frame_h, int(round(float(xyxy[3]) + roi_y1))))
                    bw = fx2 - fx1
                    bh = fy2 - fy1
                    if bw <= 0 or bh <= 0:
                        continue

                    raw_detections.append(
                        DetectionResult(
                            label=label,
                            class_id=class_id,
                            confidence=confidence,
                            bbox=(fx1, fy1, bw, bh),
                        )
                    )

        detections = self.debouncer.filter(raw_detections)

        debug_frame: Optional[np.ndarray] = None
        if draw_debug:
            debug_frame = frame.copy()
            self._draw_annotations(
                debug_frame,
                detections,
                (roi_x1, roi_y1, roi_x2, roi_y2),
                inference_ms,
            )

        return detections, debug_frame, inference_ms
