"""Best-effort cloud work isolated from the demo inference and HTTP threads."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Deque, Optional

from src.app.cloud_settings import fetch_cloud_settings
from src.app.notify import NotificationDispatcher
from src.app.ping import ping as ping_server
from src.app.token import getToken, updateToken
from src.app.fall import FallDetectionResult


logger = logging.getLogger(__name__)
_BACKOFF_SECONDS = (1.0, 2.0, 5.0, 10.0, 30.0)


@dataclass(frozen=True)
class AlertEvent:
    detection: FallDetectionResult
    enqueued_monotonic: float
    attempts: int = 0


class DemoCloudCoordinator:
    """Own every potentially blocking token, API, and notification request.

    The coordinator has no authority over camera or model state.  It communicates
    with the runtime through a status store, a bounded alert deque, and the
    ``restart_requested`` event for a verified settings change.
    """

    def __init__(
        self,
        *,
        endpoint: str,
        device_id: str,
        device_key_file: Path,
        settings_path: Path,
        token_refresh_interval: float,
        ping_interval_seconds: float,
        update_settings_interval_seconds: float,
        alert_queue_size: int,
        alert_max_age_seconds: float,
        status,
        stop_event: threading.Event,
        restart_requested: threading.Event,
    ) -> None:
        self.endpoint = str(endpoint or "")
        self.device_id = str(device_id)
        self.device_key_file = Path(device_key_file)
        self.settings_path = Path(settings_path)
        self.token_refresh_interval = float(token_refresh_interval)
        self.ping_interval_seconds = float(ping_interval_seconds)
        self.update_settings_interval_seconds = float(update_settings_interval_seconds)
        self.alert_queue_size = int(alert_queue_size)
        self.alert_max_age_seconds = float(alert_max_age_seconds)
        if self.alert_queue_size < 1:
            raise ValueError("DEMO_ALERT_QUEUE_SIZE must be positive")
        if self.alert_max_age_seconds <= 0.0:
            raise ValueError("DEMO_ALERT_MAX_AGE_SECONDS must be positive")
        self.status = status
        self.stop_event = stop_event
        self.restart_requested = restart_requested
        self._alerts: Deque[AlertEvent] = deque()
        self._alerts_lock = threading.Lock()
        self._dropped_alerts = 0
        self._token = ""
        self._device_key = ""
        self._thread = threading.Thread(target=self._run, name="lumisafe-cloud", daemon=True)
        self._started = False
        self._current_settings = self._read_local_settings()
        self._notifier = NotificationDispatcher(endpoint=self.endpoint, device_id=self.device_id)

    def start(self) -> None:
        if not self._started:
            self._started = True
            self._thread.start()

    def stop(self, timeout: float = 1.0) -> None:
        if self._started:
            self._thread.join(timeout=timeout)

    @property
    def pending_alerts(self) -> int:
        with self._alerts_lock:
            return len(self._alerts)

    @property
    def dropped_alerts(self) -> int:
        with self._alerts_lock:
            return self._dropped_alerts

    def submit_alert(self, detection: FallDetectionResult) -> bool:
        """Queue an eligible fall without ever waiting on network or a consumer."""
        if not detection.triggered:
            return False
        with self._alerts_lock:
            if len(self._alerts) >= self.alert_queue_size:
                self._alerts.popleft()
                self._dropped_alerts += 1
            self._alerts.append(AlertEvent(detection=detection, enqueued_monotonic=time.monotonic()))
            self._publish_alert_counts_locked()
        return True

    def _publish_alert_counts_locked(self) -> None:
        self.status.update_cloud(
            pending_alerts=len(self._alerts), dropped_alerts=self._dropped_alerts
        )

    def _read_local_settings(self) -> dict:
        try:
            value = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    def _read_device_key(self) -> str:
        try:
            return self.device_key_file.read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    def _drop_expired_alerts(self) -> None:
        now = time.monotonic()
        with self._alerts_lock:
            before = len(self._alerts)
            self._alerts = deque(
                event
                for event in self._alerts
                if now - event.enqueued_monotonic <= self.alert_max_age_seconds
            )
            self._dropped_alerts += before - len(self._alerts)
            self._publish_alert_counts_locked()

    def _pop_alert(self) -> Optional[AlertEvent]:
        with self._alerts_lock:
            if not self._alerts:
                return None
            event = self._alerts.popleft()
            self._publish_alert_counts_locked()
            return event

    def _retry_alert(self, event: AlertEvent) -> None:
        if event.attempts >= 2 or time.monotonic() - event.enqueued_monotonic > self.alert_max_age_seconds:
            with self._alerts_lock:
                self._dropped_alerts += 1
                self._publish_alert_counts_locked()
            return
        with self._alerts_lock:
            if len(self._alerts) >= self.alert_queue_size:
                self._alerts.popleft()
                self._dropped_alerts += 1
            self._alerts.appendleft(
                AlertEvent(event.detection, event.enqueued_monotonic, event.attempts + 1)
            )
            self._publish_alert_counts_locked()

    def _atomic_store_settings(self, settings: dict) -> None:
        """Replace cached settings only after writing a complete JSON object to disk."""
        self.settings_path.parent.mkdir(parents=True, exist_ok=True)
        file_descriptor = -1
        temporary_name = ""
        try:
            file_descriptor, temporary_name = tempfile.mkstemp(
                prefix=".settings.", suffix=".tmp", dir=str(self.settings_path.parent)
            )
            with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
                file_descriptor = -1
                json.dump(settings, handle, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, self.settings_path)
            temporary_name = ""
        finally:
            if file_descriptor >= 0:
                os.close(file_descriptor)
            if temporary_name:
                try:
                    os.unlink(temporary_name)
                except OSError:
                    pass

    def _mark_success(self) -> None:
        self.status.update_cloud(state="ONLINE", last_success_monotonic=time.monotonic())

    def _acquire_token(self) -> bool:
        if not self.endpoint:
            self.status.update_cloud(state="OFFLINE")
            return False
        if not self._device_key:
            self._device_key = self._read_device_key()
        if not self._device_key:
            self.status.update_cloud(state="UNPAIRED")
            return False
        self.status.update_cloud(state="CONNECTING")
        value = getToken(self.device_id, self._device_key, self.endpoint)
        if not value:
            self.status.update_cloud(state="OFFLINE")
            return False
        self._token = value
        self._mark_success()
        return True

    def _send_one_alert(self) -> bool:
        if not self._token:
            return True
        self._drop_expired_alerts()
        event = self._pop_alert()
        if event is None:
            return True
        delivered = self._notifier.handle_detection(event.detection, token=self._token)
        if delivered:
            self._mark_success()
            return True
        self._retry_alert(event)
        self.status.update_cloud(state="OFFLINE")
        return False

    def _poll_settings(self) -> bool:
        if not self._token:
            return True
        try:
            remote = fetch_cloud_settings(self.endpoint, self._token)
        except Exception as exc:
            logger.warning("Cloud settings request failed: %s", exc)
            return False
        if not isinstance(remote, dict) or not remote:
            # Empty and malformed responses have no authority over cached settings.
            return False
        self._mark_success()
        if remote != self._current_settings:
            try:
                self._atomic_store_settings(remote)
            except OSError as exc:
                logger.warning("Could not atomically cache cloud settings: %s", exc)
                return False
            self._current_settings = dict(remote)
            self.status.update_cloud(settings_state="RESTARTING")
            self.restart_requested.set()
        else:
            self.status.update_cloud(settings_state="CURRENT")
        return True

    def _run(self) -> None:
        self.status.update_cloud(
            state="OFFLINE", settings_state="CACHED", pending_alerts=0, dropped_alerts=0
        )
        retry_index = 0
        next_refresh = 0.0
        next_ping = 0.0
        next_settings = 0.0
        while not self.stop_event.is_set() and not self.restart_requested.is_set():
            now = time.monotonic()
            self._drop_expired_alerts()
            success = True
            if not self._token:
                success = self._acquire_token()
                now = time.monotonic()
                if success:
                    next_refresh = now + self.token_refresh_interval
                    next_ping = now
                    next_settings = now
            elif now >= next_refresh:
                self.status.update_cloud(state="CONNECTING")
                refreshed = updateToken(self._token, self.endpoint)
                if refreshed:
                    self._token = refreshed
                    self._mark_success()
                    next_refresh = time.monotonic() + self.token_refresh_interval
                else:
                    self._token = ""
                    self.status.update_cloud(state="OFFLINE")
                    success = False

            now = time.monotonic()
            if self._token and now >= next_ping:
                if ping_server(self.endpoint, self._token):
                    self._mark_success()
                    next_ping = now + self.ping_interval_seconds
                else:
                    self.status.update_cloud(state="OFFLINE")
                    success = False
                    next_ping = now + min(self.ping_interval_seconds, _BACKOFF_SECONDS[-1])
            if self._token and now >= next_settings and not self.restart_requested.is_set():
                if self._poll_settings():
                    next_settings = now + self.update_settings_interval_seconds
                else:
                    self.status.update_cloud(state="OFFLINE")
                    success = False
                    next_settings = now + min(self.update_settings_interval_seconds, _BACKOFF_SECONDS[-1])
            if self._token and not self.restart_requested.is_set():
                success = self._send_one_alert() and success

            if success:
                retry_index = 0
                delay = 0.25
            else:
                delay = _BACKOFF_SECONDS[retry_index]
                retry_index = min(retry_index + 1, len(_BACKOFF_SECONDS) - 1)
            self.stop_event.wait(delay)


__all__ = ["AlertEvent", "DemoCloudCoordinator"]
