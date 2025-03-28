from flask import Flask, request
import os
import sys
import subprocess
import time
import threading

app = Flask(__name__)

if os.geteuid() != 0:
    sys.exit("This script must be run as root (use sudo).")

def run_command(command, log=None, timeout=None):
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=timeout)
        if result.returncode != 0 and log:
            log.write(f"{time.ctime()}: {command} failed: {result.stderr}\n")
        return result.returncode == 0
    except subprocess.TimeoutExpired as e:
        if log:
            log.write(f"{time.ctime()}: {command} timed out: {str(e)}\n")
        return False

def switch_to_client_mode(ssid, password):
    with open('/var/log/pairing.log', 'a') as log:
        log.write(f"{time.ctime()}: Writing credentials...\n")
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
            os.chmod('/etc/wpa_supplicant/wpa_supplicant.conf', 0o600)
        except Exception as e:
            log.write(f"{time.ctime()}: Failed to write credentials: {str(e)}\n")
            return

        # Stop AP services
        log.write(f"{time.ctime()}: Stopping services...\n")
        run_command('systemctl stop hostapd', log)
        run_command('systemctl stop dnsmasq', log)
        run_command('pkill -9 wpa_supplicant', log)

        # Reset wlan0
        log.write(f"{time.ctime()}: Resetting wlan0...\n")
        run_command('ip link set wlan0 down', log)
        time.sleep(1)
        run_command('ip link set wlan0 up', log)

        # Start wpa_supplicant
        log.write(f"{time.ctime()}: Starting wpa_supplicant...\n")
        cmd = '/sbin/wpa_supplicant -B -i wlan0 -c /etc/wpa_supplicant/wpa_supplicant.conf -C /var/run/wpa_supplicant'
        if not run_command(cmd, log):
            log.write(f"{time.ctime()}: wpa_supplicant failed to start\n")
            return

        # Wait for association
        log.write(f"{time.ctime()}: Waiting for association...\n")
        time.sleep(15)
        if subprocess.run('iwconfig wlan0 | grep "ESSID"', shell=True).returncode == 0:
            log.write(f"{time.ctime()}: Associated with network\n")
        else:
            log.write(f"{time.ctime()}: Failed to associate, rebooting...\n")
            run_command('reboot', log)
            return

        # Restart dhcpcd instead of dhclient
        log.write(f"{time.ctime()}: Restarting dhcpcd for DHCP...\n")
        run_command('systemctl restart dhcpcd', log)

@app.route('/configure_wifi', methods=['POST'])
def configure_wifi():
    data = request.json
    ssid = data.get('ssid')
    password = data.get('password')
    if not ssid or not password:
        return "Invalid input: SSID and password required", 400

    threading.Thread(target=switch_to_client_mode, args=(ssid, password), daemon=True).start()
    return "Wi-Fi configured. Pi is connecting...", 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)