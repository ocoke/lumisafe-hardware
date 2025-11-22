import requests
from typing import Optional
import logging
logger = logging.getLogger(__name__)
from pathlib import Path
import json
# fetch cloud settings


def load_local_settings() -> dict:
    path = Path(".settings")
    if not path.exists():
        return {}
    try:
        with path.open("r") as f:
            return json.load(f)
    except (OSError, ValueError):
        logger.warning("Failed to load local settings.")
        return {}


def fetch_cloud_settings(api_url: str, token: str) -> dict:
    endpoint = api_url + "/auth/settings"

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
        logger.warning("Failed to fetch cloud settings due to network error: %s", exc)
        return {}
    
    if response.status_code != 200:
        logger.warning("Failed to fetch cloud settings: HTTP %d", response.status_code)
        return {}

    try:
        return response.json()["data"]
    except ValueError as exc:
        logger.warning("Failed to parse cloud settings JSON: %s", exc)
        return {}

def store_cloud_settings(settings: dict) -> None:
    import json
    try:
        with open(Path(".settings"), 'w') as f:
            json.dump(settings, f)
    except IOError as exc:
        logger.warning("Failed to store cloud settings: %s", exc)

def upload_cloud_settings(api_url: str, token: str) -> None:
    import json
    try:
        with open(Path(".settings"), 'r') as f:
            settings = json.load(f)
    except (IOError, ValueError) as exc:
        logger.warning("Failed to load cloud settings for upload: %s", exc)
        return

    endpoint = api_url + "/auth/settings"

    try:
        response = requests.post(
            endpoint,
            headers={
                "User-Agent": "Lumisafe/Client",
                "Authorization": f"Bearer {token}",
            },
            json={
                "settings": settings
            },
            timeout=30,
        )
    except requests.RequestException as exc:
        logger.warning("Failed to upload cloud settings due to network error: %s", exc)
        return

    if response.status_code != 200:
        logger.warning("Failed to upload cloud settings: HTTP %d", response.status_code)
        return
    
    logger.info("Cloud settings uploaded successfully.")
    return 