from __future__ import annotations

import json

import pytest

from src.app.demo_runtime import DemoConfigurationError, DemoInferenceConfig, load_web_config


def _clear_runtime_environment(monkeypatch) -> None:
    names = (
        "PREVIEW_ENABLED", "POSE_BACKEND", "POSE_MODEL_PATH", "POSE_DEVICE", "POSE_WIDTH_MULT",
        "POSE_RANGE_MM", "POSE_DETECTION_CONFIDENCE", "POSE_CONFIDENCE_THRESHOLD", "POSE_MIN_KEYPOINTS",
        "POSE_USE_SOFTMAX", "POSE_USE_ROI", "POSE_ROI_CONF", "POSE_ROI_DEPTH_MIN", "POSE_ROI_DEPTH_MAX",
        "POSE_ROI_KERNEL", "POSE_ROI_CLOSE", "POSE_ROI_DILATE", "POSE_ROI_MIN_AREA", "POSE_THREADS",
        "POSE_MED_WINDOW", "POSE_EMA", "POSE_NO_ROTATE", "POSE_FILTER_PROFILE", "FALL_BACKEND",
        "FALL_MODEL_PATH", "FALL_MODEL_DEVICE", "FALL_WINDOW_SECONDS", "FALL_TARGET_FPS",
        "FALL_SEQUENCE_LENGTH", "FALL_THRESHOLD", "FALL_MODEL_MIN_KP", "FALL_MODEL_HEATMAP_THRESH",
        "FALL_MODEL_EMA", "FALL_MIN_VALID_FRAME_RATIO", "FALL_MAX_INTERPOLATION_GAP_SECONDS",
        "FALL_RESET_GAP_SECONDS", "FALL_RESET_ABSENCE_SECONDS", "FALL_COOLDOWN_SECONDS", "API_ENDPOINT",
        "PING_INTERVAL_SECONDS", "UPDATE_SETTINGS_INTERVAL_SECONDS", "TOKEN_REFRESH_INTERVAL",
        "DEMO_WEB_ENABLED", "DEMO_WEB_HOST", "DEMO_WEB_PORT", "DEMO_WEB_JPEG_QUALITY",
        "DEMO_WEB_MAX_FPS", "DEMO_WEB_MAX_CLIENTS", "DEMO_WEB_FRAME_STALE_SECONDS",
        "DEMO_WEB_RENDER_QUEUE_SIZE", "DEMO_CAMERA_STALE_SECONDS", "DEMO_CAMERA_RETRY_SECONDS",
        "DEMO_ALERT_QUEUE_SIZE", "DEMO_ALERT_MAX_AGE_SECONDS",
    )
    for name in names:
        monkeypatch.delenv(name, raising=False)


def test_demo_config_retains_manual_constructor_contract(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _clear_runtime_environment(monkeypatch)
    (tmp_path / ".settings").write_text(json.dumps({"FALL_THRESHOLD": 0.5}), encoding="utf-8")
    monkeypatch.setenv("POSE_MODEL_PATH", "pose.pt")
    monkeypatch.setenv("FALL_BACKEND", "gru_v9")
    monkeypatch.setenv("FALL_MODEL_PATH", "fall.pt")
    monkeypatch.setenv("FALL_SEQUENCE_LENGTH", "24")
    config = DemoInferenceConfig.from_environment()
    assert config.pose_kwargs["backend"] == "yolo_v9"
    assert config.pose_kwargs["range_mm"] == 4000.0
    assert config.fall_kwargs["threshold"] == 0.5
    assert config.fall_kwargs["threshold_source"] == ".settings"
    assert config.fall_kwargs["sequence_length"] == 24


def test_headless_demo_rejects_native_preview_and_invalid_web_port(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _clear_runtime_environment(monkeypatch)
    monkeypatch.setenv("PREVIEW_ENABLED", "true")
    with pytest.raises(DemoConfigurationError, match="PREVIEW_ENABLED"):
        DemoInferenceConfig.from_environment()
    monkeypatch.setenv("PREVIEW_ENABLED", "false")
    monkeypatch.setenv("DEMO_WEB_PORT", "80")
    with pytest.raises(DemoConfigurationError, match="DEMO_WEB_PORT"):
        load_web_config()
