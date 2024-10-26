# Request an OTP from `/device/otp`

import hashlib, time, requests


def requestOTP(auth: str, deviceId: str, apiUrl: str) -> str:

    # get timestamp in ms
    timestamp = int(time.time() * 1000)

    hashText = hashlib.sha256()
    
    authText = auth + str(timestamp + 300) + deviceId

    authText = authText.encode('utf-8')

    hashText.update(authText)

    authKey = hashText.hexdigest()

    endpoint = apiUrl + "/device/otp"

    # GET request to the endpoint

    response = requests.get(endpoint, params={
        "auth": authKey,
        "deviceId": deviceId,
        "timestamp": str(timestamp),
    }, headers= {
        "User-Agent": "Lumisafe/Client"
    })

    if response.status_code == 200:
        res = response.json()
        if res['code'] == 200:
            return res['data']['otp']
    else:
        raise Exception(f"Failed to request OTP: {response.status_code} - {response.text}")
