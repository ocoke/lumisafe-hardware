from flask import Flask, request
import os

app = Flask(__name__)

@app.route('/configure_wifi', methods=['POST'])
def configure_wifi():
    data = request.json
    ssid = data.get('ssid')
    password = data.get('password')
    if not ssid or not password:
        return "Invalid input", 400

    # Write Wi-Fi credentials to wpa_supplicant.conf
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
    
    # Restart Wi-Fi client services
    os.system('sudo systemctl stop hostapd')
    os.system('sudo systemctl stop dnsmasq')
    os.system('sudo systemctl start wpa_supplicant')
    os.system('sudo dhclient wlan0')

    return "Wi-Fi configured. Reconnecting...", 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
