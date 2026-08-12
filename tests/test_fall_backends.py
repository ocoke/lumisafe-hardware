from __future__ import annotations

import numpy as np

from evaluation.backends.pphuman_stgcn import build_pphuman_input, interpret_pphuman_output
from evaluation.backends.gajuuzz_tsstg import build_tsstg_streams
from evaluation.backends.tflite_transformer import (
    TFLITE_JOINT_ORDER,
    build_tflite_input,
    tflite_upstream_exact_frame,
)
from src.detector.backend import FallWindow


def window(length):
    target = np.arange(length, dtype=np.float64) / 8
    xy = np.zeros((length, 17, 2), dtype=np.float32)
    xy[..., 0] = np.arange(17)
    xy[..., 1] = 90
    conf = np.ones((length, 17), dtype=np.float32)
    boxes = np.tile(np.array([0, 30, 240, 210], dtype=np.float32), (length, 1))
    return FallWindow(1000 + target, target, xy, xy.copy(), conf, np.ones(length, bool), boxes)


def test_tflite_shape_dtype_and_explicit_remap():
    value = build_tflite_input(window(30))
    assert value.shape == (1, 30, 51) and value.dtype == np.float32
    first_x = value.reshape(30, 17, 3)[0, :, 0]
    # Hip centering changes values equally, so pairwise order still proves the remap.
    assert np.allclose(np.diff(first_x), np.diff(np.asarray(TFLITE_JOINT_ORDER) / 240.0))


def test_tflite_no_hip_returns_unnormalized_and_horizontal_is_finite():
    xy = np.full((17, 2), [120.0, 120.0], dtype=np.float32)
    confidence = np.ones(17, dtype=np.float32)
    confidence[[11, 12]] = 0.3  # strict > 0.3 gate means no hip midpoint
    features = tflite_upstream_exact_frame(xy, confidence)
    assert np.isfinite(features).all()
    assert np.isclose(features[TFLITE_JOINT_ORDER.index(0), 0], 0.5)

    confidence[:] = 1.0
    horizontal = tflite_upstream_exact_frame(xy, confidence)
    assert np.isfinite(horizontal).all()  # centred, unscaled near-zero torso height branch


def test_pphuman_shape_and_strict_coverage():
    value = build_pphuman_input(window(50))
    assert value is not None and value.shape == (1, 2, 50, 17, 1)
    missing = window(50)
    missing.raw_xy[1, 0] = np.nan
    assert build_pphuman_input(missing) is None
    missing = window(50)
    missing.bbox_xyxy[0, 2] = missing.bbox_xyxy[0, 0]
    assert build_pphuman_input(missing) is None


def test_pphuman_fall_is_class_zero_for_logits_and_probabilities():
    logits = interpret_pphuman_output(np.array([[2.0, 1.0]]), output_kind="logits")
    assert logits.raw_score == 2.0 and 0.73 < logits.confidence < 0.74
    probabilities = interpret_pphuman_output(
        np.array([[0.8, 0.2]]), output_kind="probabilities"
    )
    assert probabilities.confidence == 0.8


def test_tsstg_reference_stream_contract():
    points, motion = build_tsstg_streams(window(30))
    assert points.shape == (1, 3, 30, 14)
    assert motion.shape == (1, 2, 29, 14)
    np.testing.assert_allclose(points[0, :, :, 13], (points[0, :, :, 1] + points[0, :, :, 2]) / 2)
