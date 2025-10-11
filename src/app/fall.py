"""Fall detection scaffolding for the Lumisafe hardware runtime."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

import numpy as np

from src.vision.pose import PoseResult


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

    def detect(self) -> Optional[FallDetectionResult]:
        """Placeholder for the actual fall detection inference."""
        if not self.is_ready():
            return None

        # Future work: run fall detection model here.
        return None
