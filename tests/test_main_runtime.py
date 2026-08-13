from __future__ import annotations

import json

import numpy as np
import pytest
from rich.console import Console

import main
import src.vision.pose as pose_module
from src.app.fall import FallDetectionResult
from src.app.notify import NotificationDispatcher


def test_get_env_defaults_when_settings_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SAMPLE_SETTING", raising=False)
    assert main.get_env("SAMPLE_SETTING", default="fallback") == "fallback"


def test_environment_precedes_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".settings").write_text('{"SAMPLE_SETTING": "cloud"}', encoding="utf-8")
    monkeypatch.setenv("SAMPLE_SETTING", "environment")
    assert main.get_env("SAMPLE_SETTING", default="fallback") == "environment"


@pytest.mark.parametrize("settings_value", (0.5, "0.5"))
def test_fall_threshold_settings_value_overrides_environment(tmp_path, monkeypatch, settings_value):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".settings").write_text(
        json.dumps({"FALL_THRESHOLD": settings_value}), encoding="utf-8"
    )
    monkeypatch.setenv("FALL_THRESHOLD", "0.7727575898170471")

    resolved = main.resolve_fall_threshold()

    assert resolved == main.ResolvedThreshold(value=0.5, source=".settings")


@pytest.mark.parametrize("settings_contents", (None, {"OTHER_SETTING": "cloud"}, "{"))
def test_fall_threshold_falls_back_to_environment_when_settings_has_no_value(
    tmp_path, monkeypatch, settings_contents
):
    monkeypatch.chdir(tmp_path)
    if settings_contents is not None:
        content = settings_contents if isinstance(settings_contents, str) else json.dumps(settings_contents)
        (tmp_path / ".settings").write_text(content, encoding="utf-8")
    monkeypatch.setenv("FALL_THRESHOLD", "0.7")

    resolved = main.resolve_fall_threshold()

    assert resolved == main.ResolvedThreshold(value=0.7, source="environment/.env")


@pytest.mark.parametrize("environment_value", (None, ""))
def test_fall_threshold_defaults_when_no_configuration_source_has_a_value(
    tmp_path, monkeypatch, environment_value
):
    monkeypatch.chdir(tmp_path)
    if environment_value is None:
        monkeypatch.delenv("FALL_THRESHOLD", raising=False)
    else:
        monkeypatch.setenv("FALL_THRESHOLD", environment_value)

    assert main.resolve_fall_threshold() == main.ResolvedThreshold(value=0.5, source="default")


@pytest.mark.parametrize(
    "value", (True, None, "", "abc", "NaN", "inf", [], {}, -0.01, 1.01)
)
def test_invalid_authoritative_fall_threshold_fails_without_environment_fallback(
    tmp_path, monkeypatch, value
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".settings").write_text(json.dumps({"FALL_THRESHOLD": value}), encoding="utf-8")
    monkeypatch.setenv("FALL_THRESHOLD", "0.7")

    with pytest.raises(main.ModelInitializationError, match=r"FALL_THRESHOLD from \.settings.*\[0,1\]"):
        main.resolve_fall_threshold()


@pytest.mark.parametrize("value", ("abc", "NaN", "inf", "-0.01", "1.01"))
def test_invalid_environment_fall_threshold_fails_with_its_source(tmp_path, monkeypatch, value):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FALL_THRESHOLD", value)

    with pytest.raises(main.ModelInitializationError, match=r"FALL_THRESHOLD from environment/\.env.*\[0,1\]"):
        main.resolve_fall_threshold()


@pytest.mark.parametrize("value", (0, 1))
def test_fall_threshold_accepts_inclusive_boundaries(tmp_path, monkeypatch, value):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".settings").write_text(json.dumps({"FALL_THRESHOLD": value}), encoding="utf-8")
    monkeypatch.setenv("FALL_THRESHOLD", "0.5")

    assert main.resolve_fall_threshold() == main.ResolvedThreshold(float(value), ".settings")


def test_fall_feature_settings_retain_environment_first_precedence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".settings").write_text(
        '{"FALL_MODEL_HEATMAP_THRESH": "0.35"}', encoding="utf-8"
    )
    monkeypatch.setenv("FALL_MODEL_HEATMAP_THRESH", "0.30")

    assert main.get_env("FALL_MODEL_HEATMAP_THRESH", default="0.3") == "0.30"


def test_run_pose_loop_passes_settings_first_threshold_and_source_to_detector(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".settings").write_text('{"FALL_THRESHOLD": 0.5}', encoding="utf-8")
    monkeypatch.setenv("FALL_THRESHOLD", "0.7")
    captured = {}

    monkeypatch.setattr(main, "load_preview_config", lambda: (False, None))
    monkeypatch.setattr(main, "PoseEstimator", lambda *args, **kwargs: object())

    class StopAfterConstruction:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            raise RuntimeError("stop after threshold capture")

    monkeypatch.setattr(main, "FallDetector", StopAfterConstruction)
    console = Console(record=True)
    with pytest.raises(main.ModelInitializationError, match="stop after threshold capture"):
        main.run_pose_loop(console, "https://example.test", "device", "key", "token")

    assert captured["threshold"] == 0.5
    assert captured["threshold_source"] == ".settings"
    assert "Fall threshold resolved: value=0.500000 source=.settings" in console.export_text()


def test_invalid_settings_threshold_stops_before_pose_or_camera_initialization(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".settings").write_text('{"FALL_THRESHOLD": "abc"}', encoding="utf-8")
    monkeypatch.setenv("FALL_THRESHOLD", "0.7")

    def unexpected_pose_initialization(*args, **kwargs):
        raise AssertionError("pose initialization must not run")

    monkeypatch.setattr(main, "PoseEstimator", unexpected_pose_initialization)
    with pytest.raises(main.ModelInitializationError, match=r"FALL_THRESHOLD from \.settings"):
        main.run_pose_loop(Console(), "https://example.test", "device", "key", "token")


def test_preview_is_disabled_without_highgui_and_validates_enabled_settings(monkeypatch):
    monkeypatch.delenv("PREVIEW_ENABLED", raising=False)
    enabled, config = main.load_preview_config()
    assert not enabled and config is None

    monkeypatch.setenv("PREVIEW_ENABLED", "true")
    monkeypatch.setenv("PREVIEW_SCALE", "0")
    try:
        main.load_preview_config()
    except main.ModelInitializationError as exc:
        assert "PREVIEW_SCALE" in str(exc)
    else:
        raise AssertionError("expected invalid enabled preview settings to fail")


def test_camera_buffers_are_copied_before_release(monkeypatch):
    events = []

    class DepthData:
        def __init__(self):
            self.depth_data = np.ones((180, 240), dtype=np.float32)
            self.confidence_data = np.ones((180, 240), dtype=np.uint8)

    frame = DepthData()

    class Camera:
        def requestFrame(self, timeout):
            return frame

        def releaseFrame(self, released):
            events.append("release")
            released.depth_data[:] = 0
            released.confidence_data[:] = 0

    fake_ac = type("AC", (), {"DepthData": DepthData})
    monkeypatch.setattr(pose_module, "ac", fake_ac)
    stream = object.__new__(pose_module.ToFStream)
    stream.camera = Camera()
    stream._opened = True
    stream._warned_closed = False
    stream.rotate_180 = False
    depth, confidence = stream.get()
    assert events == ["release"]
    assert depth is not None and confidence is not None
    assert depth.mean() == 1 and confidence.mean() == 1


def test_notification_payload_contract(monkeypatch):
    captured = {}

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return {"code": 200}

    def post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return Response()

    monkeypatch.setattr("src.app.notify.requests.post", post)
    dispatcher = NotificationDispatcher("https://example.test", "device-1")
    result = dispatcher.handle_detection(
        FallDetectionResult(True, 0.876, {"timestamp": 1234.5}), token="token"
    )
    assert result
    assert captured["json"] == {
        "deviceId": "device-1",
        "timestamp": 1234.5,
        "confidence": 87,
    }
