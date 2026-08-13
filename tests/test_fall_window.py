from __future__ import annotations

import numpy as np

from src.app.fall import FallDetector
from src.detector.backend import BackendScore, FallWindow
from src.vision.pose import PoseResult


class FakeBackend:
    backend_name = "fake"

    def __init__(self, length=24, fps=8.0, score=0.8):
        self.sequence_length = length
        self.sample_fps = fps
        self.score = score
        self.windows = []

    def score_window(self, window):
        self.windows.append(window)
        return BackendScore(raw_score=self.score, confidence=self.score)


def pose(t, *, epoch=None, present=True, x=None, monotonic=True, raw=True, box=True):
    xy = np.full((17, 2), [100.0 if x is None else x, 100.0], dtype=np.float32)
    conf = np.ones(17, dtype=np.float32)
    if not present:
        xy[:] = np.nan
        conf[:] = 0.0
    return PoseResult(
        timestamp=float(1000.0 + t if epoch is None else epoch),
        monotonic_timestamp=float(t) if monotonic else None,
        keypoints=xy,
        raw_keypoints=xy.copy() if raw and present else None,
        confidences=conf,
        valid_keypoints=17 if present else 0,
        person_present=present,
        roi_area=0,
        inference_ms=1.0,
        bbox_xyxy=np.array([50, 50, 150, 180], dtype=np.float32) if box and present else None,
    )


def detector(length=24, fps=8.0, **kwargs):
    backend = FakeBackend(length, fps)
    return FallDetector(
        backend="fake",
        target_fps=fps,
        classifier_backend=backend,
        min_keypoints=6,
        heatmap_threshold=0.25,
        **kwargs,
    ), backend


def test_readiness_uses_span_and_target_times_for_native_lengths():
    for length in (24, 30, 50):
        instance, _ = detector(length=length)
        span = (length - 1) / 8.0
        for source_time in np.arange(0.0, span, 0.05):
            instance.add_frame(pose(source_time))
        assert not instance.is_ready()
        instance.add_frame(pose(span))
        window = instance.build_window()
        assert window is not None
        np.testing.assert_allclose(window.monotonic_timestamps, np.arange(length) / 8.0)


def test_preview_readiness_properties_are_observational_and_clipped():
    instance, _ = detector(length=3, fps=2.0)
    instance.add_frame(pose(0.0))
    assert instance.buffered_span_seconds == 0.0
    assert instance.readiness_fraction == 0.0
    instance.add_frame(pose(0.5))
    assert np.isclose(instance.buffered_span_seconds, 0.5)
    assert np.isclose(instance.readiness_fraction, 0.5)
    before = len(instance.buffer)
    instance.add_frame(pose(1.0))
    assert instance.is_ready()
    assert instance.readiness_fraction == 1.0
    assert len(instance.buffer) == before + 1


def test_short_gap_interpolates_and_long_gap_stays_missing():
    instance, _ = detector(length=3, fps=10.0, max_interpolation_gap_seconds=0.25)
    instance.add_frame(pose(0.0, x=0.0))
    instance.add_frame(pose(0.2, x=20.0))
    window = instance.build_window()
    assert window is not None
    assert np.isclose(window.xy[1, 0, 0], 10.0)

    long_gap, _ = detector(length=3, fps=2.0, max_interpolation_gap_seconds=0.25, reset_gap_seconds=2.0)
    long_gap.add_frame(pose(0.0))
    long_gap.add_frame(pose(1.0))
    window = long_gap.build_window()
    assert window is not None and np.isnan(window.xy[1]).all()


def test_no_person_blocks_interpolation_and_absence_clears_readiness():
    instance, _ = detector(length=3, fps=10.0, reset_absence_seconds=0.15)
    instance.add_frame(pose(0.0))
    instance.add_frame(pose(0.1, present=False))
    instance.add_frame(pose(0.2, present=False))
    instance.add_frame(pose(0.3, present=False))
    assert not instance.is_ready()
    assert len(instance.buffer) == 1
    instance.add_frame(pose(0.4, present=True))
    assert len(instance.buffer) == 1
    assert not instance.is_ready()


def test_nonincreasing_and_source_gap_reset():
    instance, _ = detector(length=3, fps=2.0, reset_gap_seconds=0.75)
    instance.add_frame(pose(1.0))
    instance.add_frame(pose(1.0))
    assert len(instance.buffer) == 1
    instance.add_frame(pose(2.0))
    assert len(instance.buffer) == 1


def test_legacy_pose_without_monotonic_gets_distinct_ingestion_time(monkeypatch):
    instance, _ = detector(length=2, fps=100.0)
    times = iter([10.0, 10.02])
    monkeypatch.setattr("src.app.fall.time.monotonic", lambda: next(times))
    instance.add_frame(pose(0, monotonic=False))
    instance.add_frame(pose(0, monotonic=False))
    assert [sample.monotonic_timestamp for sample in instance.buffer] == [10.0, 10.02]


def test_valid_ratio_boundary_and_metadata():
    instance, backend = detector(
        length=10,
        fps=10.0,
        min_valid_frame_ratio=0.70,
        threshold_source=".settings",
    )
    for index in range(10):
        instance.add_frame(pose(index / 10, present=index >= 3))
    detection = instance.detect()
    assert detection is not None and detection.triggered
    assert detection.metadata["backend"] == "fake"
    assert detection.metadata["model_sequence_length"] == 10
    assert detection.metadata["valid_frame_ratio"] == 0.7
    assert detection.metadata["raw_score"] == 0.8
    assert detection.metadata["threshold"] == 0.5
    assert detection.metadata["threshold_source"] == ".settings"
    assert len(backend.windows) == 1


def test_operational_threshold_controls_detection_independently_of_backend_metadata():
    instance, backend = detector(length=3, fps=2.0, threshold=0.5)
    backend.score = 0.5
    for timestamp in (0.0, 0.5, 1.0):
        instance.add_frame(pose(timestamp))
    detection = instance.detect()
    assert detection is not None and detection.triggered

    below_threshold, backend = detector(length=3, fps=2.0, threshold=0.5)
    backend.score = 0.499999
    for timestamp in (0.0, 0.5, 1.0):
        below_threshold.add_frame(pose(timestamp))
    detection = below_threshold.detect()
    assert detection is not None and not detection.triggered


def test_numpy_dictionary_path_and_invalid_output():
    instance, backend = detector(length=3, fps=2.0)
    target = np.arange(3, dtype=np.float64) / 2
    xy = np.full((3, 17, 2), 100.0, dtype=np.float32)
    values = {
        "xy": xy,
        "kp_conf": np.ones((3, 17), dtype=np.float32),
        "present": np.ones(3, dtype=bool),
        "epoch_timestamps": 1000 + target,
        "monotonic_timestamps": target,
    }
    assert instance.detect(values) is not None
    backend.score = np.nan
    assert instance.detect(values) is None


def test_fallwindow_shapes_are_enforced():
    instance, _ = detector(length=3, fps=2.0)
    bad = FallWindow(
        epoch_timestamps=np.arange(3, dtype=np.float64),
        monotonic_timestamps=np.arange(3, dtype=np.float64),
        xy=np.empty((3, 16, 2), dtype=np.float32),
        raw_xy=np.empty((3, 17, 2), dtype=np.float32),
        kp_conf=np.empty((3, 17), dtype=np.float32),
        present=np.ones(3, dtype=bool),
        bbox_xyxy=np.empty((3, 4), dtype=np.float32),
    )
    assert instance.detect(bad) is None


def test_all_zero_and_sparse_explicit_inputs_are_no_decision():
    instance, backend = detector(length=10, fps=10.0, min_valid_frame_ratio=0.70)
    target = np.arange(10, dtype=np.float64) / 10
    zeros = FallWindow(
        epoch_timestamps=1000 + target,
        monotonic_timestamps=target,
        xy=np.zeros((10, 17, 2), dtype=np.float32),
        raw_xy=np.zeros((10, 17, 2), dtype=np.float32),
        kp_conf=np.ones((10, 17), dtype=np.float32),
        present=np.ones(10, dtype=bool),
        bbox_xyxy=np.zeros((10, 4), dtype=np.float32),
    )
    assert instance.detect(zeros) is None
    assert not backend.windows


def test_backend_native_sequence_length_cannot_be_overridden():
    backend = FakeBackend(length=30, fps=8.0)
    try:
        FallDetector(
            backend="fake",
            target_fps=8.0,
            sequence_length=24,
            classifier_backend=backend,
        )
    except ValueError as exc:
        assert "native length 30" in str(exc)
    else:
        raise AssertionError("expected incompatible sequence length to fail")


def test_malformed_buffered_pose_returns_no_decision():
    instance, _ = detector(length=2, fps=10.0)
    malformed = pose(0.0)
    malformed.keypoints = np.zeros((3, 2), dtype=np.float32)
    instance.add_frame(malformed)
    instance.add_frame(pose(0.1))
    assert instance.detect() is None
