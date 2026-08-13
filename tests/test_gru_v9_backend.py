from __future__ import annotations

import numpy as np
import pytest
import torch

from src.app.fall import FallDetector
from src.detector.backend import FallWindow, GRUV9Backend
from src.detector.detector import PoseGRUAttnClassifier


def write_state(path):
    torch.save(PoseGRUAttnClassifier(k=17, f=6).state_dict(), path)


def make_window():
    timestamps = np.arange(24, dtype=np.float64) / 8.0
    xy = np.full((24, 17, 2), 120.0, dtype=np.float32)
    confidence = np.ones((24, 17), dtype=np.float32)
    boxes = np.tile(np.array([60, 30, 180, 210], dtype=np.float32), (24, 1))
    return FallWindow(
        epoch_timestamps=1000.0 + timestamps,
        monotonic_timestamps=timestamps,
        xy=xy,
        raw_xy=xy.copy(),
        kp_conf=confidence,
        present=np.ones(24, dtype=bool),
        bbox_xyxy=boxes,
    )


def test_gru_v9_strict_native_contract_and_finite_score(tmp_path):
    model_path = tmp_path / "gru_v9_local.pt"
    write_state(model_path)
    backend = GRUV9Backend(str(model_path), device="cpu")

    assert backend.backend_name == "gru_v9"
    assert backend.sequence_length == 24
    assert backend.sample_fps == 8.0
    score = backend.score_window(make_window())
    assert score is not None
    assert np.isfinite(score.raw_score)
    assert 0.0 <= score.confidence <= 1.0


@pytest.mark.parametrize(
    ("sequence_length", "sample_fps"), [(23, 8.0), (25, 8.0), (24, 7.0)]
)
def test_gru_v9_rejects_non_native_temporal_settings(tmp_path, sequence_length, sample_fps):
    with pytest.raises(ValueError, match="requires"):
        GRUV9Backend(
            str(tmp_path / "missing.pt"),
            sequence_length=sequence_length,
            sample_fps=sample_fps,
        )


def test_fall_detector_routes_gru_v9_and_exposes_readiness(tmp_path):
    model_path = tmp_path / "gru_v9_local.pt"
    write_state(model_path)
    detector = FallDetector(
        backend="gru_v9",
        model_path=str(model_path),
        model_device="cpu",
        sequence_length=24,
        target_fps=8.0,
    )
    assert detector.backend_name == "gru_v9"
    assert detector.readiness_fraction == 0.0
    assert detector.buffered_span_seconds == 0.0
