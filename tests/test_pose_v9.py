from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.vision.pose import PoseEstimator
from src.vision.pose_v9 import depth_to_v9_rgb


class Array:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value


def result(boxes=(), box_conf=(), xy=None, kp_conf=None, speed=4.5):
    count = len(boxes)
    if xy is None:
        xy = np.empty((count, 17, 2), dtype=np.float32)
    if kp_conf is None:
        kp_conf = np.empty((count, 17), dtype=np.float32)
    return SimpleNamespace(
        boxes=SimpleNamespace(
            xyxy=Array(np.asarray(boxes, dtype=np.float32).reshape(count, 4)),
            conf=Array(np.asarray(box_conf, dtype=np.float32)),
        ),
        keypoints=SimpleNamespace(xy=Array(xy), conf=Array(kp_conf)),
        speed={} if speed is None else {"inference": speed},
    )


class FakeYOLO:
    task = "pose"
    names = {0: "person"}

    def __init__(self, live_result):
        self.model = SimpleNamespace(kpt_shape=[17, 3])
        self.live_result = live_result
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            return [result()]
        return [self.live_result]


def make_estimator(tmp_path, live_result, **kwargs):
    path = tmp_path / "v9_fp32.pt"
    path.write_bytes(b"test-double")
    fake = FakeYOLO(live_result)
    estimator = PoseEstimator(
        str(path),
        backend="yolo_v9",
        yolo_factory=lambda _: fake,
        device=kwargs.pop("device", "auto"),
        confidence_threshold=kwargs.pop("confidence_threshold", 0.25),
        min_keypoints=kwargs.pop("min_keypoints", 6),
        **kwargs,
    )
    return estimator, fake


def test_exact_depth_conversion_and_three_channels():
    depth = np.zeros((180, 240), dtype=np.float32)
    depth[0, :7] = [np.nan, np.inf, -np.inf, -1, 0, 4000, 5000]
    rgb = depth_to_v9_rgb(depth)
    assert rgb.shape == (180, 240, 3)
    assert rgb.dtype == np.uint8
    assert rgb[0, :, 0].tolist()[:7] == [0, 0, 0, 0, 0, 255, 255]
    np.testing.assert_array_equal(rgb[..., 0], rgb[..., 1])
    np.testing.assert_array_equal(rgb[..., 1], rgb[..., 2])


def test_unsupported_depth_shape_is_rejected():
    with pytest.raises(ValueError, match="native depth shape"):
        depth_to_v9_rgb(np.zeros((240, 240), dtype=np.float32))


def test_local_missing_model_fails_before_yolo_factory(tmp_path):
    called = False

    def factory(_):
        nonlocal called
        called = True

    with pytest.raises(FileNotFoundError, match="local file"):
        PoseEstimator(str(tmp_path / "missing.pt"), backend="yolo_v9", yolo_factory=factory)
    assert not called


def test_no_detection_returns_explicit_empty_pose(tmp_path):
    estimator, fake = make_estimator(tmp_path, result(), device="auto")
    pose = estimator.process(
        np.zeros((180, 240), dtype=np.float32),
        np.zeros((180, 240), dtype=np.uint8),
        timestamp=123.0,
        monotonic_timestamp=7.0,
    )
    assert pose is not None
    assert pose.timestamp == 123.0 and pose.monotonic_timestamp == 7.0
    assert pose.keypoints.shape == (17, 2) and np.isnan(pose.keypoints).all()
    assert np.array_equal(pose.confidences, np.zeros(17, dtype=np.float32))
    assert not pose.person_present and pose.raw_keypoints is None and pose.bbox_xyxy is None
    assert "device" not in fake.calls[0] and "device" not in fake.calls[1]


def test_selects_highest_detection_and_pads_coordinates(tmp_path):
    xy = np.full((2, 17, 2), [20.0, 40.0], dtype=np.float32)
    xy[1] = [100.0, 90.0]
    xy[1, 0] = [500.0, 90.0]
    confidence = np.full((2, 17), 0.8, dtype=np.float32)
    confidence[1, 1] = 0.1
    live = result(
        boxes=[[1, 2, 30, 40], [10, 20, 150, 160]],
        box_conf=[0.2, 0.9],
        xy=xy,
        kp_conf=confidence,
    )
    estimator, _ = make_estimator(tmp_path, live, min_keypoints=15)
    pose = estimator.process(np.zeros((180, 240)), np.zeros((180, 240)))
    assert pose is not None and pose.person_present
    np.testing.assert_allclose(pose.bbox_xyxy, [10, 50, 150, 190])
    assert np.isnan(pose.raw_keypoints[0]).all()
    assert np.isnan(pose.keypoints[1]).all() and pose.confidences[1] == 0.0
    np.testing.assert_allclose(pose.keypoints[2], [100, 120])
    assert pose.valid_keypoints == 15


def test_shape_mismatch_and_malformed_schema_fail(tmp_path):
    estimator, _ = make_estimator(tmp_path, result())
    assert estimator.process(np.zeros((180, 240)), np.zeros((10, 10))) is None
    path = tmp_path / "bad.pt"
    path.write_bytes(b"bad")

    class Bad(FakeYOLO):
        task = "detect"

    with pytest.raises(RuntimeError, match="expected task='pose'"):
        PoseEstimator(str(path), backend="yolo_v9", yolo_factory=lambda _: Bad(result()))
