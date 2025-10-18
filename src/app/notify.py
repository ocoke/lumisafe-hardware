"""Notification scaffolding for fall detection events."""
from __future__ import annotations

from typing import Optional

from src.app.fall import FallDetectionResult


class NotificationDispatcher:
    """Placeholder responsible for pushing alerts to the Lumisafe API."""

    def __init__(self, endpoint: str, device_id: str) -> None:
        self.endpoint = endpoint
        self.device_id = device_id

    def handle_detection(
        self,
        detection: FallDetectionResult,
        *,
        token: Optional[str] = None,
    ) -> None:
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

        # Future work: call the Lumisafe API (e.g. /auth/push/all) with the
        # supplied token and the device context.
        return None
