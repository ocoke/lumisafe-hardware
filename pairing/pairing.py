from flask import Flask, request
import os
import sys
import subprocess

app = Flask(__name__)

# Ensure script runs as root
if os.geteuid() != 0:
    sys.exit("This script must be run as root (use sudo).")

def run_command(command):
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        return f"Command failed: {result.stderr}"
    return None

@app.route('/configure_wifi', methods=['POST'])
def configure_wifi():
    data = request.json
    ssid = data.get('ssid')
    password = data.get('password')
    print(ssid, password)
    if not ssid or not password:
        return "Invalid input: SSID {} and password {} required".format(ssid, password), 400

    # Write Wi-Fi credentials
    try:
        with open('/etc/wpa_supplicant/wpa_supplicant.conf', 'w') as f:
            f.write(f"""
ctrl_interface=DIR=/var/run/wpa_supplicant GROUP=netdev
update_config=1
country=US

network={{
    ssid="{ssid}"
    psk="{password}"
}}
""")
    except Exception as e:
        return f"Failed to write credentials: {str(e)}", 500

    # Switch from AP to client mode
    commands = [
        'systemctl stop hostapd',
        'systemctl stop dnsmasq',
        'systemctl start wpa_supplicant',
        'dhclient wlan0'
    ]
    for cmd in commands:
        error = run_command(cmd)
        if error:
            return f"Network switch failed: {error}", 500

    return "Wi-Fi configured. Pi is connecting...", 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
