"""Fall detection scaffolding for the Lumisafe hardware runtime."""
from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple, Union

import numpy as np

from src.detector.detector import PoseFallClassifier
from src.vision.pose import PoseResult


logger = logging.getLogger(__name__)


@dataclass
class FallDetectionResult:
    """Represents the output of the fall detection stage."""

    triggered: bool
    confidence: float
    metadata: dict


class FallDetector:
    """Temporal buffer + neural classifier wrapper."""

    def __init__(
        self,
        window_seconds: float = 3.0,
        target_fps: float = 8.0,
        *,
        model_path: Optional[str] = None,
        model_device: str = "auto",
        threshold: float = 0.5,
        min_keypoints: int = 6,
        heatmap_threshold: float = 0.30,
        feature_ema: float = 0.0,
        sequence_length: Optional[int] = None,
    ) -> None:
        self.window_seconds = window_seconds
        self.target_fps = target_fps
        self.window_size = max(1, int(round(window_seconds * target_fps)))
        self.sequence_length = sequence_length or self.window_size
        self.threshold = float(threshold)
        self.buffer: Deque[PoseResult] = deque(maxlen=self.window_size)
        self.classifier: Optional[PoseFallClassifier] = None

        if model_path:
            try:
                self.classifier = PoseFallClassifier(
                    model_path=model_path,
                    device=model_device,
                    min_kps=min_keypoints,
                    heatmap_threshold=heatmap_threshold,
                    feature_ema=feature_ema,
                    sequence_length=self.sequence_length,
                )
                logger.info(
                    "Fall detector loaded (%s, threshold=%.2f)",
                    model_device,
                    self.threshold,
                )
            except Exception as exc:  # pragma: no cover - depends on filesystem/torch
                logger.warning("Failed to initialize fall detector: %s", exc)

    def set_threshold(self, value: float) -> None:
        self.threshold = float(value)

    def add_frame(self, pose: PoseResult) -> None:
        self.buffer.append(pose)

    def is_ready(self) -> bool:
        return len(self.buffer) == self.buffer.maxlen

    def as_numpy(self) -> np.ndarray:
        """Return the buffered keypoints as (T,K,2) for compatibility."""
        if not self.buffer:
            return np.empty((0, 0, 0), dtype=np.float32)
        stacked = np.stack([frame.keypoints for frame in self.buffer], axis=0)
        return stacked.astype(np.float32)

    def _buffer_arrays(self) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if not self.is_ready():
            return None
        xy = np.stack([frame.keypoints for frame in self.buffer], axis=0).astype(np.float32)
        kp_conf = np.stack([frame.confidences for frame in self.buffer], axis=0).astype(np.float32)
        present = np.array([1 if frame.person_present else 0 for frame in self.buffer], dtype=np.float32)
        return xy, kp_conf, present

    def _normalize_inputs(
        self,
        sequence: Union[None, np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray], dict],
        confidences: Optional[np.ndarray],
        present: Optional[np.ndarray],
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if sequence is None:
            return self._buffer_arrays()

        xy: Optional[np.ndarray] = None
        kp_conf = confidences
        pres = present

        if isinstance(sequence, dict):
            xy = sequence.get("xy") or sequence.get("xy_240")
            kp_conf = kp_conf or sequence.get("kp_conf")
            pres = pres or sequence.get("present")
        elif isinstance(sequence, (tuple, list)):
            if len(sequence) >= 1:
                xy = sequence[0]
            if len(sequence) >= 2 and kp_conf is None:
                kp_conf = sequence[1]
            if len(sequence) >= 3 and pres is None:
                pres = sequence[2]
        elif isinstance(sequence, np.ndarray):
            xy = sequence
        else:
            logger.warning("Unsupported fall detection sequence type: %s", type(sequence).__name__)
            return None

        if xy is None:
            return None

        xy = np.asarray(xy, dtype=np.float32)
        if xy.ndim != 3 or xy.shape[-1] != 2:
            logger.warning("Unexpected fall detection input shape %s", xy.shape)
            return None

        T, K, _ = xy.shape
        if kp_conf is None:
            kp_conf = np.ones((T, K), dtype=np.float32)
        else:
            kp_conf = np.asarray(kp_conf, dtype=np.float32)
        if pres is None:
            pres = np.ones((T,), dtype=np.float32)
        else:
            pres = np.asarray(pres, dtype=np.float32)

        if kp_conf.shape[:2] != (T, K):
            logger.warning("kp_conf shape %s does not match sequence %s", kp_conf.shape, xy.shape)
            return None
        if pres.shape[0] != T:
            logger.warning("present shape %s does not match sequence length %s", pres.shape, T)
            return None

        return xy, kp_conf, pres

    def detect(
        self,
        sequence: Union[None, np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray], dict] = None,
        *,
        confidences: Optional[np.ndarray] = None,
        present: Optional[np.ndarray] = None,
    ) -> Optional[FallDetectionResult]:
        """Score buffered poses or an explicit sequence."""

        if self.classifier is None:
            return None

        inputs = self._normalize_inputs(sequence, confidences, present)
        if inputs is None:
            return None

        xy, kp_conf, pres = inputs
        triggered, prob = self.classifier.predict(xy, kp_conf, pres, threshold=self.threshold)
        metadata = {
            "timestamp": self.buffer[-1].timestamp if self.buffer else time.time(),
            "probability": prob,
            "threshold": self.threshold,
        }
        return FallDetectionResult(triggered=triggered, confidence=prob, metadata=metadata)
