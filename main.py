import src.app.requestOTP as requestOTP
import os
import uuid
from dotenv import load_dotenv
from rich import print
from rich.console import Console

load_dotenv()



ENDPOINT = os.getenv("API_ENDPOINT")
AUTH = os.getenv("OTP_SECRET")

try:
    with open('.device', 'r') as file:
        DEVICE_ID = file.read().strip()
except:
    with open('.device', 'w') as file:
        deviceUuid = str(uuid.uuid4())
        file.write(deviceUuid)
        DEVICE_ID = deviceUuid

if not ENDPOINT or not AUTH:
    raise ValueError("API_ENDPOINT and OTP_SECRET must be set in environment variables.")

IS_BINDED = os.path.isfile('.device.lock')


def main():
    console = Console()
    if not IS_BINDED:
        console.log("Device is not binded with a user.")
        console.log("Please open Lumisafe App, 'Devices', and press the add button to enter the One-Time-Code to bind your device.")

        with console.status("[bold green]Requesting an One-Time Code...") as status:
            otp = requestOTP.requestOTP(AUTH, DEVICE_ID, ENDPOINT)
        
        console.log("Your One-Time-Code is: [bold]{}".format(otp))

        input("Press Enter after you have entered the One-Time-Code in the app...")

        


    return

if __name__ == "__main__":
    main()