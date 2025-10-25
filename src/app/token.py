"""Helpers for interacting with device authentication tokens."""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import requests


logger = logging.getLogger(__name__)


def getToken(deviceId: str, deviceKey: str, apiUrl: str) -> Optional[str]:
    """Request a new token using the device credentials."""

    endpoint = apiUrl + "/token"

    try:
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
    except requests.RequestException as exc:
        logger.warning("Failed to get token due to network error: %s", exc)
        return None

    if response.status_code != 200:
        logger.warning(
            "Failed to get token: status %s - %s",
            response.status_code,
            response.text,
        )
        return None

    try:
        res: Dict[str, Any] = response.json()
    except ValueError as exc:
        logger.warning("Failed to decode token response JSON: %s", exc)
        return None

    if res.get("code") != 200:
        logger.warning("Failed to get token: %s", res.get("message"))
        return None

    data = res.get("data") or {}
    token_value = data.get("token")
    if not token_value:
        logger.warning("Token response missing token payload: %s", res)
        return None

    return str(token_value)


def updateToken(token: str, apiUrl: str) -> Optional[str]:
    """Refresh an existing token via the JWT-protected endpoint."""

    endpoint = apiUrl + "/auth/token"

    try:
        response = requests.get(
            endpoint,
            headers={
                "User-Agent": "Lumisafe/Client",
                "Authorization": f"Bearer {token}",
            },
            timeout=30,
        )
    except requests.RequestException as exc:
        logger.warning("Failed to update token due to network error: %s", exc)
        return None

    if response.status_code != 200:
        logger.warning(
            "Failed to update token: status %s - %s",
            response.status_code,
            response.text,
        )
        return None

    try:
        res: Dict[str, Any] = response.json()
    except ValueError as exc:
        logger.warning("Failed to decode token refresh response JSON: %s", exc)
        return None

    if res.get("code") != 200:
        logger.warning("Failed to update token: %s", res.get("message"))
        return None

    data = res.get("data") or {}
    token_value = data.get("token")
    if not token_value:
        logger.warning("Token refresh response missing token payload: %s", res)
        return None

    return str(token_value)
