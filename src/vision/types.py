"""Stable vision result types shared by pose backends."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class PoseResult:
    """Application-facing result for one valid sensor frame."""

    timestamp: float
    keypoints: np.ndarray
    confidences: np.ndarray
    valid_keypoints: int
    person_present: bool
    roi_area: int
    inference_ms: float
    monotonic_timestamp: Optional[float] = None
    raw_keypoints: Optional[np.ndarray] = None
    bbox_xyxy: Optional[np.ndarray] = None
    detection_confidence: float = 0.0
