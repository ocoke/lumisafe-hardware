"""Helpers for interacting with device authentication tokens."""
from __future__ import annotations

from typing import Any, Dict

import requests


def getToken(deviceId: str, deviceKey: str, apiUrl: str) -> str:
    """Request a new token using the device credentials."""

    endpoint = apiUrl + "/token"

    response = requests.get(
        endpoint,
        headers={
            "User-Agent": "Lumisafe/Client",
        },
        params={
            "deviceId": deviceId,
            "deviceKey": deviceKey,
        },
        timeout=30,
    )

    if response.status_code != 200:
        raise RuntimeError(f"Failed to get token: {response.status_code} - {response.text}")

    res: Dict[str, Any] = response.json()
    if res.get("code") != 200:
        raise RuntimeError(f"Failed to get token: {res.get('message')}")

    return str(res["data"]["token"])


def updateToken(token: str, apiUrl: str) -> str:
    """Refresh an existing token via the JWT-protected endpoint."""

    endpoint = apiUrl + "/auth/token"

    response = requests.get(
        endpoint,
        headers={
            "User-Agent": "Lumisafe/Client",
            "Authorization": f"Bearer {token}",
        },
        timeout=30,
    )

    if response.status_code != 200:
        raise RuntimeError(f"Failed to update token: {response.status_code} - {response.text}")

    res: Dict[str, Any] = response.json()
    if res.get("code") != 200:
        raise RuntimeError(f"Failed to update token: {res.get('message')}")

    return str(res["data"]["token"])
