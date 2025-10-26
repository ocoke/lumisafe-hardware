import requests

def update_uptime(ping_period, device_id, endpoint, token):
    # ping period is in seconds
    try:
        url = endpoint + "/auth/on"

        requests.post(
            url,
            headers={
                "User-Agent": "Lumisafe/Client",
                "Authorization": f"Bearer {token}",
            },
            json={"deviceId": device_id, "pingPeriod": ping_period},
            timeout=15,
        )

        return True

    except requests.RequestException as e:
        print(f"Failed to update uptime: {e}")
        return False

def ping(endpoint, token):
    try:
        url = endpoint + "/auth/ping"

        response = requests.get(
            url,
            headers={
                "User-Agent": "Lumisafe/Client",
                "Authorization": f"Bearer {token}",
            },
            timeout=15,
        )

        if response.status_code == 200:
            return True
        else:
            print(f"Ping failed with status code: {response.status_code}")
            return False

    except requests.RequestException as e:
        print(f"Ping request failed: {e}")
        return False