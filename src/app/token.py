import requests

def getToken(deviceId: str, deviceKey: str, apiUrl: str):
    endpoint = apiUrl + "/device"

    response = requests.get(endpoint, headers={
        "User-Agent": "Lumisafe/Client"
    }, params={
        "deviceId": deviceId,
        "deviceKey": deviceKey,
    })

    if response.status_code == 200:
        res = response.json()
        if res['code'] == 200:
            return res['data']['token']
        else:
            raise Exception(f"Failed to get token: {res['message']}")
    else:
        raise Exception(f"Failed to get token: {response.status_code} - {response.text}")

def updateToken(token: str, apiUrl: str):
    endpoint = apiUrl + "/auth/token"

    response = requests.post(endpoint, headers={
        "User-Agent": "Lumisafe/Client",
        "Authorization": f"Bearer {token}"
    })

    if response.status_code == 200:
        res = response.json()
        if res['code'] == 200:
            return res['data']['token']
        else:
            raise Exception(f"Failed to update token: {res['message']}")
    else:
        raise Exception(f"Failed to update token: {response.status_code} - {response.text}")
    