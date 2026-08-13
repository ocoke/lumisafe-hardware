"""Model-neutral production fall-classifier contracts."""
from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Optional, Protocol, runtime_checkable

import numpy as np

from src.detector.detector import PoseFallClassifier


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FallWindow:
    epoch_timestamps: np.ndarray
    monotonic_timestamps: np.ndarray
    xy: np.ndarray
    raw_xy: np.ndarray
    kp_conf: np.ndarray
    present: np.ndarray
    bbox_xyxy: np.ndarray


@dataclass(frozen=True)
class BackendScore:
    raw_score: float
    confidence: float


@runtime_checkable
class FallClassifierBackend(Protocol):
    backend_name: str
    sequence_length: int
    sample_fps: float

    def score_window(self, window: FallWindow) -> Optional[BackendScore]: ...


class LegacyGRUBackend:
    """Production adapter retaining the deployed GRU implementation."""

    backend_name = "legacy_gru"

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "auto",
        min_keypoints: int = 6,
        heatmap_threshold: float = 0.30,
        feature_ema: float = 0.0,
        sequence_length: int = 24,
        sample_fps: float = 8.0,
    ) -> None:
        self.sequence_length = int(sequence_length)
        self.sample_fps = float(sample_fps)
        self.classifier = PoseFallClassifier(
            model_path=model_path,
            device=device,
            min_kps=min_keypoints,
            heatmap_threshold=heatmap_threshold,
            feature_ema=feature_ema,
            sequence_length=self.sequence_length,
        )
        smoke_xy = np.full((self.sequence_length, 17, 2), [120.0, 120.0], dtype=np.float32)
        smoke_conf = np.ones((self.sequence_length, 17), dtype=np.float32)
        smoke_present = np.ones((self.sequence_length,), dtype=np.float32)
        smoke_score = float(self.classifier.score(smoke_xy, smoke_conf, smoke_present))
        if not np.isfinite(smoke_score) or not 0.0 <= smoke_score <= 1.0:
            raise ValueError(f"GRU smoke inference returned {smoke_score!r}")

    def score_window(self, window: FallWindow) -> Optional[BackendScore]:
        if window.xy.shape != (self.sequence_length, 17, 2):
            return None
        try:
            raw = float(
                self.classifier.score(window.xy, window.kp_conf, window.present.astype(np.float32))
            )
        except (RuntimeError, TypeError, ValueError):
            return None
        if not np.isfinite(raw):
            return None
        return BackendScore(raw_score=raw, confidence=float(np.clip(raw, 0.0, 1.0)))


class GRUV9Backend(LegacyGRUBackend):
    """Named staging adapter for the evaluated v9 GRU feature/model contract."""

    backend_name = "gru_v9"
    native_sequence_length = 24
    native_sample_fps = 8.0
    expected_model_bytes = 494_909

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "auto",
        min_keypoints: int = 6,
        heatmap_threshold: float = 0.30,
        feature_ema: float = 0.0,
        sequence_length: int = native_sequence_length,
        sample_fps: float = native_sample_fps,
    ) -> None:
        if int(sequence_length) != self.native_sequence_length:
            raise ValueError(
                "gru_v9 requires FALL_SEQUENCE_LENGTH=24; "
                f"received {sequence_length!r}"
            )
        if float(sample_fps) != self.native_sample_fps:
            raise ValueError(
                "gru_v9 requires FALL_TARGET_FPS=8.0; "
                f"received {sample_fps!r}"
            )
        try:
            actual_bytes = Path(model_path).stat().st_size
        except OSError:
            actual_bytes = None
        if actual_bytes is not None and actual_bytes != self.expected_model_bytes:
            logger.warning(
                "gru_v9 model size is %d bytes; benchmark artifact record is %d bytes "
                "(informational warning only)",
                actual_bytes,
                self.expected_model_bytes,
            )
        super().__init__(
            model_path,
            device=device,
            min_keypoints=min_keypoints,
            heatmap_threshold=heatmap_threshold,
            feature_ema=feature_ema,
            sequence_length=self.native_sequence_length,
            sample_fps=self.native_sample_fps,
        )

    def score_window(self, window: FallWindow) -> Optional[BackendScore]:
        score = super().score_window(window)
        if score is None or not 0.0 <= score.raw_score <= 1.0:
            return None
        return score


__all__ = [
    "BackendScore",
    "FallClassifierBackend",
    "FallWindow",
    "GRUV9Backend",
    "LegacyGRUBackend",
]
