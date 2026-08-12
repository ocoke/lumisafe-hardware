"""Offline adapter for punpayut's 30-frame TFLite Transformer."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.detector.backend import BackendScore, FallWindow


TFLITE_JOINT_ORDER = [15, 3, 7, 1, 11, 13, 5, 9, 0, 16, 4, 8, 2, 12, 14, 6, 10]
LEFT_HIP, RIGHT_HIP = 4, 13
LEFT_SHOULDER, RIGHT_SHOULDER = 6, 15


def _midpoint(features: np.ndarray, left: int, right: int) -> Optional[np.ndarray]:
    left_ok = features[left, 2] > 0.3
    right_ok = features[right, 2] > 0.3
    if left_ok and right_ok:
        return (features[left, :2] + features[right, :2]) * 0.5
    if left_ok:
        return features[left, :2].copy()
    if right_ok:
        return features[right, :2].copy()
    return None


def tflite_upstream_exact_frame(xy_240: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    """Convert one padded COCO17 frame to the documented upstream feature order."""
    xy = np.asarray(xy_240, dtype=np.float32)
    conf = np.asarray(confidence, dtype=np.float32)
    valid = (
        np.isfinite(xy).all(axis=1)
        & np.isfinite(conf)
        & (xy[:, 0] >= 0.0)
        & (xy[:, 0] < 240.0)
        & (xy[:, 1] >= 30.0)
        & (xy[:, 1] < 210.0)
    )
    features = np.zeros((17, 3), dtype=np.float32)
    features[valid, 0] = xy[valid, 0] / 240.0
    features[valid, 1] = (xy[valid, 1] - 30.0) / 180.0
    features[valid, 2] = np.clip(conf[valid], 0.0, 1.0)
    features = features[TFLITE_JOINT_ORDER]
    hips = _midpoint(features, LEFT_HIP, RIGHT_HIP)
    if hips is None:
        return features
    valid_features = features[:, 2] > 0.0
    features[valid_features, :2] -= hips
    shoulders = _midpoint(features, LEFT_SHOULDER, RIGHT_SHOULDER)
    if shoulders is not None:
        torso_height = abs(float(shoulders[1]))
        if np.isfinite(torso_height) and torso_height >= 1e-5:
            features[valid_features, :2] /= torso_height
    return features


def build_tflite_input(window: FallWindow, *, confidence_gate: float = 0.0) -> np.ndarray:
    if window.xy.shape != (30, 17, 2) or window.kp_conf.shape != (30, 17):
        raise ValueError("TFLite Transformer requires 30 COCO17 frames")
    confidence = np.clip(window.kp_conf, 0.0, 1.0).copy()
    confidence[confidence < confidence_gate] = 0.0
    frames = [
        tflite_upstream_exact_frame(window.xy[index], confidence[index])
        for index in range(30)
    ]
    result = np.stack(frames).reshape(1, 30, 51).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("TFLite features contain non-finite values")
    return result


class TFLiteTransformerBackend:
    backend_name = "tflite_transformer"
    sequence_length = 30

    def __init__(
        self,
        model_path: str,
        *,
        sample_fps: float = 8.0,
        confidence_gate: float = 0.0,
        interpreter_factory: Optional[Any] = None,
    ) -> None:
        self.sample_fps = float(sample_fps)
        self.confidence_gate = float(confidence_gate)
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        if interpreter_factory is None:
            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError:
                try:
                    from tflite_runtime.interpreter import Interpreter
                except ImportError as exc:
                    raise RuntimeError("install the isolated LiteRT/TFLite evaluation runtime") from exc
            interpreter_factory = Interpreter
        self.interpreter = interpreter_factory(model_path=str(path))
        self.interpreter.allocate_tensors()
        inputs = self.interpreter.get_input_details()
        outputs = self.interpreter.get_output_details()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("expected one TFLite input and one output")
        self.input_detail, self.output_detail = inputs[0], outputs[0]
        if self.input_detail["name"].split(":")[0] != "input_features":
            raise ValueError(f"unexpected input name {self.input_detail['name']!r}")
        if tuple(self.input_detail["shape"]) != (1, 30, 51):
            raise ValueError(f"unexpected input shape {self.input_detail['shape']}")
        if np.dtype(self.input_detail["dtype"]) != np.dtype(np.float32):
            raise ValueError("TFLite input must be float32")
        if tuple(self.output_detail["shape"]) != (1, 1):
            raise ValueError(f"unexpected output shape {self.output_detail['shape']}")

    def score_window(self, window: FallWindow) -> Optional[BackendScore]:
        try:
            features = build_tflite_input(window, confidence_gate=self.confidence_gate)
            self.interpreter.set_tensor(self.input_detail["index"], features)
            self.interpreter.invoke()
            raw = float(np.asarray(self.interpreter.get_tensor(self.output_detail["index"])).reshape(-1)[0])
        except (RuntimeError, TypeError, ValueError):
            return None
        if not np.isfinite(raw):
            return None
        return BackendScore(raw_score=raw, confidence=float(np.clip(raw, 0.0, 1.0)))
