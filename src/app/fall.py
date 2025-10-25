"""Fall detection scaffolding for the Lumisafe hardware runtime."""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

import numpy as np

from src.vision.pose import PoseResult


logger = logging.getLogger(__name__)


@dataclass
class FallDetectionResult:
    """Represents the output of the fall detection stage."""

    triggered: bool
    confidence: float
    metadata: dict


class FallDetector:
    """Temporal buffer used to host the fall detection model input."""

    def __init__(self, window_seconds: float = 3.0, target_fps: float = 8.0) -> None:
        self.window_seconds = window_seconds
        self.target_fps = target_fps
        self.window_size = max(1, int(round(window_seconds * target_fps)))
        self.buffer: Deque[PoseResult] = deque(maxlen=self.window_size)

    def add_frame(self, pose: PoseResult) -> None:
        self.buffer.append(pose)

    def is_ready(self) -> bool:
        return len(self.buffer) == self.buffer.maxlen

    def as_numpy(self) -> np.ndarray:
        """Return the buffered sequence as (T, K, 2) array for downstream models."""
        if not self.buffer:
            return np.empty((0, 0, 0), dtype=np.float32)
        stacked = np.stack([frame.keypoints for frame in self.buffer], axis=0)
        return stacked.astype(np.float32)

    def detect(self, sequence: Optional[np.ndarray] = None) -> Optional[FallDetectionResult]:
        """Run the fall classifier on the buffered poses or an explicit sequence.

        Parameters
        ----------
        sequence:
            Optional ``np.ndarray`` shaped ``(T, K, 2)`` containing the
            chronological pose keypoints to score.  When omitted the method
            falls back to the internally buffered poses and therefore requires
            :meth:`is_ready` to return ``True`` first.
        """

        if sequence is None:
            if not self.is_ready():
                return None
            sequence = self.as_numpy()

        if sequence.size == 0:
            return None

        if sequence.ndim != 3 or sequence.shape[-1] != 2:
            logger.warning(
                "Unexpected fall detection input shape. Expected (T, K, 2), got %s",
                sequence.shape,
            )
            return None

        # Future work: run fall detection model here using ``sequence``.
        return None
