import requests

def bindDevice(otp: str, type: str, apiUrl: str):
    endpoint = apiUrl + "/device"

    response = requests.post(endpoint, json={
        "otp": otp,
        "type": type,
        "name": "Lumisafe Device"
    }, headers= {
        "User-Agent": "Lumisafe/Client"
    })

    if response.status_code == 200:
        res = response.json()
        if res['code'] == 200:
            return res['data']
    else:
        raise Exception(f"Failed to request OTP: {response.status_code} - {response.text}")