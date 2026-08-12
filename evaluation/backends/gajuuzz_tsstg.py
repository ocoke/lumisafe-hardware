"""Unlicensed TSSTG reference preprocessing; disabled for production/distribution."""
from __future__ import annotations

import numpy as np

from src.detector.backend import FallWindow


COCO13 = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
FALL_CLASS_INDEX = 6


def build_tsstg_streams(window: FallWindow) -> tuple[np.ndarray, np.ndarray]:
    if window.xy.shape != (30, 17, 2):
        raise ValueError("TSSTG reference requires 30 COCO17 frames")
    points = np.zeros((30, 14, 3), dtype=np.float32)
    selected_xy = window.xy[:, COCO13].copy()
    selected_conf = window.kp_conf[:, COCO13].copy()
    selected_xy[..., 1] -= 30.0
    selected_xy[..., 0] /= 240.0
    selected_xy[..., 1] /= 180.0
    selected = np.concatenate([selected_xy, selected_conf[..., None]], axis=-1)
    selected = np.nan_to_num(selected, nan=0.0, posinf=0.0, neginf=0.0)
    for frame_index, frame in enumerate(selected):
        coordinate_min = frame[:, :2].min(axis=0)
        coordinate_max = frame[:, :2].max(axis=0)
        span = coordinate_max - coordinate_min
        scaled = frame.copy()
        valid_axes = span > 1e-8
        scaled[:, :2][:, valid_axes] = (
            2.0
            * (frame[:, :2][:, valid_axes] - coordinate_min[valid_axes])
            / span[valid_axes]
            - 1.0
        )
        points[frame_index, :13] = scaled
        # COCO13 positions 1 and 2 are left/right shoulders; upstream averages score too.
        points[frame_index, 13] = (scaled[1] + scaled[2]) * 0.5
    point_stream = points.transpose(2, 0, 1)[None, ...]
    motion_stream = np.diff(points[:, :, :2], axis=0).transpose(2, 0, 1)[None, ...]
    return point_stream.astype(np.float32), motion_stream.astype(np.float32)
