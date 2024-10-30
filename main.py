import src.app.otp as requestOTP
import src.app.device as device
import os
import uuid
from dotenv import load_dotenv
from rich import print
from rich.console import Console
import src.app.token as token
import time

# Load environment variables from .env
load_dotenv()


ENDPOINT = os.getenv("API_ENDPOINT")
AUTH = os.getenv("OTP_SECRET")

try:
    with open('.device', 'r') as file:
        DEVICE_ID = file.read().strip()
except:
    # if there is no .device file, create one with a new UUID
    with open('.device', 'w') as file:
        deviceUuid = str(uuid.uuid4())
        file.write(deviceUuid)
        DEVICE_ID = deviceUuid

if not ENDPOINT or not AUTH:
    raise ValueError("API_ENDPOINT and OTP_SECRET must be set in environment variables.")


# If there is no .device.key file, the device is not binded
IS_BINDED = os.path.isfile('.device.key')


def main():
    TOKEN = ""
    console = Console()
    if not IS_BINDED:
        console.log("Device is not binded with a user.")
        console.log("Please open Lumisafe App, 'Devices', and press the add button to enter the One-Time-Code to bind your device.")

        with console.status("[bold green]Requesting an One-Time Code...") as status:
            otp = requestOTP.requestOTP(AUTH, DEVICE_ID, ENDPOINT)
        
        console.log("Your One-Time-Code is: [bold]{}".format(otp))

        input("Press Enter after you have entered the One-Time-Code in the app...")

        with console.status("[bold green]Binding device...") as status:
            bindData = None
            attempts = 0
            while not bindData or not bindData['deviceKey'] or not bindData['token']:
                bindData = device.bindDevice(otp, DEVICE_ID, ENDPOINT)
                if attempts != 0:
                    console.log("Binding failed. Retrying...")
                if attempts > 5:
                    console.log("Binding failed. Please try again later.")
                    return
                attempts += 1
                time.sleep(3)
            
            console.log("Device binded successfully.")
            # Write device key to file
            with open('.device.key', 'w') as file:
                file.write(bindData['deviceKey'])
            # Set token
            TOKEN = bindData['token']
        
        console.log("[bold green]Your device is now binded with the user.")

    else:
        with open('.device.key', 'r') as file:
            deviceKey = file.read().strip()
        console.log("Device is already binded with a user.")
        with console.status("[bold green]Trying to get token from .device.key file...") as status:
            # get the token from the device key
            TOKEN = token.getToken(DEVICE_ID, deviceKey, ENDPOINT)
        console.log("[bold green]Token refreshed successfully.")
        

    # Main loop

    return

if __name__ == "__main__":
    main()