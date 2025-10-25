"""Helpers for registering a device with the Lumisafe backend."""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import requests


logger = logging.getLogger(__name__)


def bindDevice(otp: str, device_type: str, apiUrl: str) -> Optional[Dict[str, Any]]:
    """Bind the local hardware to a user account via the OTP flow."""

    endpoint = apiUrl + "/device"

    try:
        response = requests.post(
            endpoint,
            json={
                "otp": otp,
                "type": device_type,
                "name": "Lumisafe Device",
            },
            headers={
                "User-Agent": "Lumisafe/Client",
            },
            timeout=30,
        )
    except requests.RequestException as exc:
        logger.warning("Failed to bind device due to network error: %s", exc)
        return None

    if response.status_code != 200:
        logger.warning(
            "Failed to bind device: status %s - %s",
            response.status_code,
            response.text,
        )
        return None

    try:
        res = response.json()
    except ValueError as exc:
        logger.warning("Failed to decode bind response JSON: %s", exc)
        return None

    if res.get("code") != 200:
        logger.warning("Failed to bind device: %s", res.get("message"))
        return None

    data = res.get("data")
    if not isinstance(data, dict):
        logger.warning("Bind response did not include expected data payload: %s", res)
        return None

    return data
