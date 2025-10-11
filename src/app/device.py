"""Helpers for registering a device with the Lumisafe backend."""
from __future__ import annotations

from typing import Any, Dict

import requests


def bindDevice(otp: str, device_type: str, apiUrl: str) -> Dict[str, Any]:
    """Bind the local hardware to a user account via the OTP flow."""

    endpoint = apiUrl + "/device"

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

    if response.status_code != 200:
        raise RuntimeError(f"Failed to bind device: {response.status_code} - {response.text}")

    res = response.json()
    if res.get("code") != 200:
        raise RuntimeError(f"Failed to bind device: {res.get('message')}")

    return res["data"]
