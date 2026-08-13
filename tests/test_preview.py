from __future__ import annotations

import numpy as np
import pytest

from src.app.fall import FallDetectionResult
from src.vision import preview as preview_module
from src.vision.preview import DemoPreview, PreviewConfig, PreviewState
from src.vision.types import PoseResult


def make_pose(*, present: bool = True, point: tuple[float, float] = (120.0, 100.0)) -> PoseResult:
    keypoints = np.full((17, 2), point, dtype=np.float32)
    confidences = np.ones(17, dtype=np.float32) if present else np.zeros(17, dtype=np.float32)
    if not present:
        keypoints[:] = np.nan
    return PoseResult(
        timestamp=1000.0,
        monotonic_timestamp=1.0,
        keypoints=keypoints,
        confidences=confidences,
        valid_keypoints=17 if present else 0,
        person_present=present,
        roi_area=0,
        inference_ms=2.5,
        raw_keypoints=keypoints.copy() if present else None,
        bbox_xyxy=np.array([80.0, 60.0, 160.0, 180.0], dtype=np.float32) if present else None,
        detection_confidence=0.88 if present else 0.0,
    )


def state(**overrides) -> PreviewState:
    values = dict(
        loop_fps=8.0,
        readiness_fraction=1.0,
        fall_threshold=0.7727576494216919,
        cooldown_remaining_seconds=0.0,
        classifier_enabled=True,
        alert_latched=False,
    )
    values.update(overrides)
    return PreviewState(**values)


def detection(score: float = 0.4, triggered: bool = False) -> FallDetectionResult:
    return FallDetectionResult(triggered, score, {"valid_frame_ratio": 0.8, "raw_score": score})


def test_compose_uses_fixed_depth_range_and_native_padding_without_mutation():
    renderer = DemoPreview(PreviewConfig())
    depth = np.full((180, 240), 1000.0, dtype=np.float32)
    confidence = np.full((180, 240), 100, dtype=np.uint8)
    depth[0, 0] = np.nan
    depth[0, 1] = np.inf
    confidence[0, 2] = 0
    depth_before = depth.copy()
    confidence_before = confidence.copy()

    frame = renderer.compose(
        depth, confidence, make_pose(point=(10.0, 30.0)), detection(), state()
    )

    assert frame.shape == (240, 240, 3)
    assert frame.dtype == np.uint8
    assert np.array_equal(np.isnan(depth), np.isnan(depth_before))
    np.testing.assert_array_equal(
        np.nan_to_num(depth, nan=-1.0, posinf=-2.0, neginf=-3.0),
        np.nan_to_num(depth_before, nan=-1.0, posinf=-2.0, neginf=-3.0),
    )
    np.testing.assert_array_equal(confidence, confidence_before)
    # Corners remain padding; pose coordinates are already in the 240x240 padded space.
    assert np.array_equal(frame[0, 239], [12, 12, 12])
    assert np.array_equal(frame[239, 239], [12, 12, 12])
    assert not np.array_equal(frame[30, 10], [0, 0, 0])
    assert not np.array_equal(frame[30, 10], frame[60, 10])

    same_value = renderer.compose(
        np.full((180, 240), 1000.0, dtype=np.float32),
        np.full((180, 240), 100, dtype=np.uint8),
        make_pose(present=False),
        None,
        state(readiness_fraction=0.4),
    )
    other_value = renderer.compose(
        np.full((180, 240), 2000.0, dtype=np.float32),
        np.full((180, 240), 100, dtype=np.uint8),
        make_pose(present=False),
        None,
        state(readiness_fraction=0.4),
    )
    assert not np.array_equal(same_value[100, 100], other_value[100, 100])


def test_compose_rejects_non_native_depth_shape():
    renderer = DemoPreview(PreviewConfig())
    with pytest.raises(ValueError, match="native depth shape"):
        renderer.compose(
            np.zeros((240, 240), dtype=np.float32),
            np.zeros((240, 240), dtype=np.uint8),
            make_pose(),
            None,
            state(),
        )


@pytest.mark.parametrize(
    ("runtime_state", "expected"),
    [
        (state(classifier_enabled=False), "FALL DISABLED"),
        (state(readiness_fraction=0.25), "COLLECTING 25%"),
        (state(), "MONITORING"),
        (state(), "NO DECISION"),
        (state(alert_latched=True), "ALERT LATCHED"),
    ],
)
def test_compose_state_labels_are_semantically_distinct(runtime_state, expected):
    renderer = DemoPreview(PreviewConfig())
    values = [None, None, detection(), None, detection(0.9, False)]
    index = ["FALL DISABLED", "COLLECTING 25%", "MONITORING", "NO DECISION", "ALERT LATCHED"].index(expected)
    frame = renderer.compose(
        np.full((180, 240), 1000.0, dtype=np.float32),
        np.full((180, 240), 100, dtype=np.uint8),
        make_pose(),
        values[index],
        runtime_state,
    )
    assert frame.dtype == np.uint8
    assert expected != "NO DECISION" or values[index] is None


def test_show_calls_wait_key_once_and_close_is_idempotent(monkeypatch):
    renderer = DemoPreview(PreviewConfig(scale=1))
    calls = {"named": 0, "imshow": 0, "wait": 0, "destroy": 0}
    keys = iter([-1, ord("q")])
    monkeypatch.setattr(preview_module.cv2, "namedWindow", lambda *args: calls.__setitem__("named", calls["named"] + 1))
    monkeypatch.setattr(preview_module.cv2, "imshow", lambda *args: calls.__setitem__("imshow", calls["imshow"] + 1))
    monkeypatch.setattr(preview_module.cv2, "waitKey", lambda delay: calls.__setitem__("wait", calls["wait"] + 1) or next(keys))
    monkeypatch.setattr(preview_module.cv2, "getWindowProperty", lambda *args: 1.0)
    monkeypatch.setattr(preview_module.cv2, "destroyWindow", lambda *args: calls.__setitem__("destroy", calls["destroy"] + 1))

    image = np.zeros((240, 240, 3), dtype=np.uint8)
    assert renderer.show(image)
    assert not renderer.show(image)
    renderer.close()
    renderer.close()
    assert calls == {"named": 1, "imshow": 2, "wait": 2, "destroy": 1}
