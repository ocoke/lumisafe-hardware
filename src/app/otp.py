"""Request OTP codes from the Lumisafe backend."""
from __future__ import annotations

import hashlib
import logging
import time
from typing import Optional

import requests


logger = logging.getLogger(__name__)


def requestOTP(auth: str, deviceId: str, apiUrl: str) -> Optional[str]:
    timestamp = int(time.time() * 1000)
    hash_text = hashlib.sha256()
    auth_text = (auth + str(timestamp + 300) + deviceId).encode("utf-8")
    hash_text.update(auth_text)
    authKey = hash_text.hexdigest()

    endpoint = apiUrl + "/device/otp"
    try:
        response = requests.get(
            endpoint,
            params={
                "auth": authKey,
                "deviceId": deviceId,
                "timestamp": str(timestamp),
            },
            headers={
                "User-Agent": "Lumisafe/Client",
            },
            timeout=30,
        )
    except requests.RequestException as exc:
        logger.warning("Failed to request OTP due to network error: %s", exc)
        return None

    if response.status_code != 200:
        logger.warning(
            "Failed to request OTP: status %s - %s",
            response.status_code,
            response.text,
        )
        return None

    try:
        res = response.json()
    except ValueError as exc:
        logger.warning("Failed to decode OTP response JSON: %s", exc)
        return None

    if res.get("code") != 200:
        logger.warning("Failed to request OTP: %s", res.get("message"))
        return None

    data = res.get("data") or {}
    otp_value = data.get("otp")
    if not otp_value:
        logger.warning("OTP response did not include an OTP code: %s", res)
        return None

    return str(otp_value)
