import os
import base64
import requests
from typing import Optional

def get_latest_image(folder: str) -> Optional[str]:
    """
    Returns the full path of the most recently modified image file in the folder.
    Only files with .png, .jpg, or .jpeg extensions are considered.
    """
    # List all image files in the folder.
    files = [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    if not files:
        return None
    # Choose the file with the latest modification time.
    latest_file = max(files, key=os.path.getmtime)
    return latest_file

def upload_image(image_path: str, upload_s: str) -> None:
    """
    Reads the image file, encodes it in base64, and uploads it via a POST request.
    """
    upload_url = "https://lumisafe-capture-test-workers.junx.me" + upload_s
    try:
        with open(image_path, "rb") as f:
            img_data = f.read()
        encoded_image = base64.b64encode(img_data).decode("utf-8")
        payload = {"image": encoded_image}
        response = requests.post(upload_url, json=payload)
        if response.ok:
            print(f"Successfully uploaded: {os.path.basename(image_path)}")
        else:
            print(f"Failed upload (status {response.status_code}): {response.text}")
    except Exception as e:
        print("Error during upload:", e)
