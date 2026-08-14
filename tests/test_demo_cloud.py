from __future__ import annotations

import threading

from src.app.demo_cloud import DemoCloudCoordinator
from src.app.fall import FallDetectionResult
from src.vision.web_preview import StatusStore


def _coordinator(tmp_path) -> DemoCloudCoordinator:
    return DemoCloudCoordinator(
        endpoint="",
        device_id="device",
        device_key_file=tmp_path / ".device.key",
        settings_path=tmp_path / ".settings",
        token_refresh_interval=60,
        ping_interval_seconds=60,
        update_settings_interval_seconds=60,
        alert_queue_size=2,
        alert_max_age_seconds=120,
        status=StatusStore(),
        stop_event=threading.Event(),
        restart_requested=threading.Event(),
    )


def test_cloud_alert_queue_is_bounded_and_discards_oldest(tmp_path):
    cloud = _coordinator(tmp_path)
    for score in (0.1, 0.2, 0.3):
        assert cloud.submit_alert(FallDetectionResult(True, score, {}))
    assert cloud.pending_alerts == 2
    assert cloud.dropped_alerts == 1


def test_changed_nonempty_settings_are_atomically_cached_and_restart_requested(tmp_path):
    cloud = _coordinator(tmp_path)
    cloud._token = "token"
    cloud._current_settings = {"FALL_THRESHOLD": 0.5}
    cloud._atomic_store_settings = lambda values: (tmp_path / ".settings").write_text("{}", encoding="utf-8")
    from src.app import demo_cloud as module

    original = module.fetch_cloud_settings
    module.fetch_cloud_settings = lambda endpoint, token: {"FALL_THRESHOLD": 0.6}
    try:
        assert cloud._poll_settings()
    finally:
        module.fetch_cloud_settings = original
    assert cloud.restart_requested.is_set()
