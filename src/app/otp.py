"""Request OTP codes from the Lumisafe backend."""
from __future__ import annotations

import hashlib
import time

import requests


def requestOTP(auth: str, deviceId: str, apiUrl: str) -> str:
    timestamp = int(time.time() * 1000)
    hash_text = hashlib.sha256()
    auth_text = (auth + str(timestamp + 300) + deviceId).encode("utf-8")
    hash_text.update(auth_text)
    authKey = hash_text.hexdigest()

    endpoint = apiUrl + "/device/otp"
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

    if response.status_code != 200:
        raise RuntimeError(f"Failed to request OTP: {response.status_code} - {response.text}")

    res = response.json()
    if res.get("code") != 200:
        raise RuntimeError(f"Failed to request OTP: {res.get('message')}")

    return res["data"]["otp"]
