from __future__ import annotations

import numpy as np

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
