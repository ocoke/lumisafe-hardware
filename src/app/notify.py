"""Notification scaffolding for fall detection events."""
from __future__ import annotations

from typing import Optional

from src.app.fall import FallDetectionResult
import requests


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
        """Placeholder hook to emit alerts when a fall is confirmed.

        Parameters
        ----------
        detection:
            The result returned by :class:`~src.app.fall.FallDetector`. The
            actual notification implementation will inspect ``detection`` to
            decide whether to alert caregivers and what payload to send.
        token:
            Latest JWT token to authenticate with the backend. Passed as an
            optional keyword argument so future implementations can reuse it
            without changing the call site signature.
        """

        if not detection.triggered:
            return

        endpoint = self.endpoint + "/auth/push/all" # push all for now

        metadata = detection.metadata or {}
        timestamp = metadata.get("timestamp") if isinstance(metadata, dict) else getattr(metadata, "timestamp", None)

        response = requests.post(
            endpoint,
            headers={
                "User-Agent": "Lumisafe/Client",
                "Authorization": f"Bearer {token}",
            },
            json={
                "deviceId": self.device_id,
                "timestamp": timestamp,
                # round confidence to percentage int
                "confidence": int(detection.confidence * 100),
            },
            timeout=30,
        )

        if response.status_code != 200:
            return False
        elif response.json().get("code") != 200:
            return False
        
        return True
