"""Offline unit tests for TemporalDebouncer and YoloDetector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from yolo_perception.detector import DetectionResult, TemporalDebouncer, YoloDetector


@dataclass
class _FakeTensor:
    """Minimal tensor stub supporting .cpu().numpy()."""

    data: np.ndarray

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.data


class _FakeBoxes:
    """Minimal Ultralytics Boxes stub."""

    def __init__(
        self,
        xyxy: list[list[float]],
        conf: list[float],
        cls: list[int],
    ) -> None:
        self.xyxy = _FakeTensor(np.asarray(xyxy, dtype=np.float32))
        self.conf = _FakeTensor(np.asarray(conf, dtype=np.float32))
        self.cls = _FakeTensor(np.asarray(cls, dtype=np.float32))

    def __len__(self) -> int:
        return int(self.conf.data.shape[0])


class _FakeResult:
    """Minimal Ultralytics Results stub."""

    def __init__(self, names: dict[int, str], boxes: _FakeBoxes) -> None:
        self.names = names
        self.boxes = boxes


def _make_detection(label: str, confidence: float = 0.9) -> DetectionResult:
    return DetectionResult(
        label=label,
        class_id=0,
        confidence=confidence,
        bbox=(10, 10, 20, 20),
    )


def test_debouncer_disabled_passthrough() -> None:
    """Disabled debouncer should return detections unchanged on first frame."""
    debouncer = TemporalDebouncer(enabled=False, window_size=5, min_hits=3)
    dets = [_make_detection("cone")]
    assert debouncer.filter(dets) == dets


def test_debouncer_min_hits_and_rollover() -> None:
    """Debouncer should gate until min_hits and drop stale labels after rollover."""
    debouncer = TemporalDebouncer(enabled=True, window_size=4, min_hits=3)
    cone = [_make_detection("cone")]

    assert debouncer.filter(cone) == []    # window: [C] -> 1 hit
    assert debouncer.filter(cone) == []    # window: [C, C] -> 2 hits
    assert debouncer.filter(cone) == cone  # window: [C, C, C] -> 3 hits (emitted)

    assert debouncer.filter([]) == []      # window: [C, C, C, _] -> 3 hits, no dets
    assert debouncer.filter([]) == []      # window: [C, C, _, _] -> 2 hits
    assert debouncer.filter(cone) == []    # window: [C, _, _, C] -> 2 hits (< 3, dropped)
    assert debouncer.filter(cone) == []    # window: [_, _, C, C] -> 2 hits (< 3, dropped)
    assert debouncer.filter(cone) == cone  # window: [_, C, C, C] -> 3 hits (emitted)


@patch("yolo_perception.detector.YOLO")
def test_roi_bbox_remapping_and_clamping(mock_yolo_cls: MagicMock) -> None:
    """ROI predictions should be remapped to full-frame pixels and clamped."""
    mock_model = MagicMock()
    mock_yolo_cls.return_value = mock_model

    fake_result = _FakeResult(
        names={0: "person"},
        boxes=_FakeBoxes(
            xyxy=[[-5.0, 5.0, 120.0, 95.0]],
            conf=[0.85],
            cls=[0],
        ),
    )
    mock_model.predict.return_value = [fake_result]

    config: dict[str, Any] = {
        "model": {"path": "dummy.pt", "imgsz": 416, "device": "cpu", "half": False},
        "roi": {"enabled": True, "x_ratio": [0.25, 0.75], "y_ratio": [0.10, 0.90]},
        "debounce": {"enabled": False},
    }
    detector = YoloDetector(config=config, warmup=False)

    # Frame: height=100, width=200 -> ROI x=[50, 150], y=[10, 90] (shape 80x100)
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    detections, debug_frame, _ = detector.process(frame, draw_debug=True)

    assert debug_frame is not None
    assert mock_model.predict.call_args.kwargs["source"].shape == (80, 100, 3)
    assert len(detections) == 1
    # (-5+50, 5+10, min(200, 120+50), min(100, 95+10)) -> (45, 15, 170, 100) => w=125, h=85
    assert detections[0].bbox == (45, 15, 125, 85)


@patch("yolo_perception.detector.YOLO")
def test_class_filter_and_per_class_conf(mock_yolo_cls: MagicMock) -> None:
    """Whitelist and per_class_conf overrides should filter detections accurately."""
    mock_model = MagicMock()
    mock_yolo_cls.return_value = mock_model

    fake_result = _FakeResult(
        names={0: "person", 1: "stop_sign", 2: "cone"},
        boxes=_FakeBoxes(
            xyxy=[
                [10.0, 10.0, 30.0, 30.0],
                [40.0, 10.0, 60.0, 30.0],
                [70.0, 10.0, 90.0, 30.0],
            ],
            conf=[0.90, 0.45, 0.30],
            cls=[0, 1, 2],
        ),
    )
    mock_model.predict.return_value = [fake_result]

    config: dict[str, Any] = {
        "model": {
            "path": "dummy.pt",
            "imgsz": 416,
            "device": "cpu",
            "half": False,
            "conf_threshold": 0.60,
        },
        "class_filter": {
            "enabled": True,
            "whitelist": ["stop_sign", "cone"],
            "per_class_conf": {"cone": 0.25},
        },
        "roi": {"enabled": False},
        "debounce": {"enabled": False},
    }
    detector = YoloDetector(config=config, warmup=False)

    # Lower per-class threshold must propagate to base_conf passed to YOLO.predict
    assert detector.base_conf == 0.25

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    detections, _, _ = detector.process(frame, draw_debug=False)

    assert mock_model.predict.call_args.kwargs["conf"] == 0.25
    # "person" excluded by whitelist; "stop_sign" (0.45 < 0.60) excluded; "cone" (0.30 >= 0.25) kept
    assert [d.label for d in detections] == ["cone"]
