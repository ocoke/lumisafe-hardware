"""Notification scaffolding for fall detection events."""
from __future__ import annotations

import logging
from typing import Optional

import requests

from src.app.fall import FallDetectionResult

logger = logging.getLogger(__name__)


class NotificationDispatcher:
    def __init__(self, endpoint: str, device_id: str) -> None:
        self.endpoint = endpoint
        self.device_id = device_id

    def handle_detection(
        self,
        detection: FallDetectionResult,
        *,
        token: Optional[str] = None,
    ) -> bool:
        """Emit an alert when a fall is confirmed."""

        if not detection.triggered:
            return False

        endpoint = self.endpoint + "/auth/push/all"  # push all for now
        metadata = detection.metadata or {}
        timestamp = metadata.get("timestamp") if isinstance(metadata, dict) else getattr(metadata, "timestamp", None)

        try:
            response = requests.post(
                endpoint,
                headers={
                    "User-Agent": "Lumisafe/Client",
                    "Authorization": f"Bearer {token}",
                },
                json={
                    "deviceId": self.device_id,
                    "timestamp": timestamp,
                    "confidence": int(detection.confidence * 100),
                },
                timeout=30,
            )
        except requests.Timeout:
            logger.warning("Notification request to %s timed out (ignored).", endpoint)
            return False
        except requests.RequestException as exc:
            logger.warning("Notification request to %s failed: %s", endpoint, exc)
            return False

        if response.status_code != 200:
            logger.warning("Notification request rejected with HTTP %s.", response.status_code)
            return False

        payload = response.json()
        if payload.get("code") != 200:
            logger.warning("Notification API returned error payload: %s", payload)
            return False

        return True
