#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import subprocess
import time
import threading
import shutil  # Used for check_command_exists
from flask import Flask, request

# --- Configuration ---
LOG_FILE_PATH = '/var/log/pairing.log'
WPA_CONF_PATH = '/etc/wpa_supplicant/wpa_supplicant.conf'
WPA_CTRL_PATH = '/var/run/wpa_supplicant' # Control interface socket directory
WLAN_IF = 'wlan0'                      # Wireless interface
ASSOCIATION_TIMEOUT = 30               # Seconds to wait for Wi-Fi association
DHCP_TIMEOUT = 20                      # Seconds to wait after restarting dhcpcd for IP
PING_TIMEOUT = 5                       # Seconds timeout for ping commands
# --- End Configuration ---

app = Flask(__name__)

# --- Root Check ---
# Ensure the script is run as root, necessary for network commands and file writes.
if os.geteuid() != 0:
    sys.exit("This script must be run as root (use sudo).")

# --- Helper Functions ---

def run_command(command, log=None, timeout=None, check=False):
    """
    Executes a shell command and logs its success or failure.

    Args:
        command (str): The command string to execute.
        log (file object, optional): File object for logging. Defaults to None.
        timeout (int, optional): Timeout in seconds for the command. Defaults to None.
        check (bool, optional): If True, raises CalledProcessError on failure. Defaults to False.

    Returns:
        bool: True if the command succeeded (return code 0), False otherwise.
              If check=True, returns CompletedProcess on success or raises error.
    """
    try:
        if log:
            log.write(f"{time.ctime()}: Running command: {command}\n")
        result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=timeout, check=check)
        if result.returncode != 0:
            if log:
                log.write(f"{time.ctime()}: Command failed (Code {result.returncode}): {command}\n")
                log.write(f"{time.ctime()}: Stderr: {result.stderr.strip()}\n")
            return False
        if log:
             log.write(f"{time.ctime()}: Command success: {command}\n")
             # Optionally log stdout if needed: log.write(f"Stdout: {result.stdout.strip()}\n")
        return True # Command succeeded
    except subprocess.TimeoutExpired:
        if log:
            log.write(f"{time.ctime()}: Command timed out: {command}\n")
        return False
    except subprocess.CalledProcessError as e:
        # This exception is only raised if check=True
        if log:
            log.write(f"{time.ctime()}: Command failed with check=True (Code {e.returncode}): {command}\n")
            log.write(f"{time.ctime()}: Stderr: {e.stderr.strip()}\n")
        raise # Re-raise the exception if check=True was used
    except Exception as e:
        if log:
            log.write(f"{time.ctime()}: An unexpected error occurred running command: {command}\n")
            log.write(f"{time.ctime()}: Error: {str(e)}\n")
        return False


def check_command_exists(command):
    """Checks if a command exists in the system's PATH."""
    return shutil.which(command) is not None


def switch_to_client_mode(ssid, password):
    """
    Handles the complete process of switching the Raspberry Pi from AP mode
    to client mode using the provided Wi-Fi credentials.
    """
    # Ensure log directory exists (optional, depends on system setup)
    # os.makedirs(os.path.dirname(LOG_FILE_PATH), exist_ok=True)

    with open(LOG_FILE_PATH, 'a') as log:
        log.write(f"\n{time.ctime()}: === Starting Switch to Client Mode ===\n")
        log.write(f"{time.ctime()}: Target SSID: {ssid}\n") # Avoid logging password directly

        # 1. Write Credentials
        log.write(f"{time.ctime()}: Writing credentials to {WPA_CONF_PATH}...\n")
        try:
            # Ensure the control interface directory exists
            os.makedirs(WPA_CTRL_PATH, exist_ok=True, mode=0o770) # drwxrwx---
            # Optionally change group ownership if needed, e.g., to 'netdev'
            # import grp
            # gid = grp.getgrnam('netdev').gr_gid
            # os.chown(WPA_CTRL_PATH, 0, gid) # (user root, group netdev)

            with open(WPA_CONF_PATH, 'w') as f:
                f.write(f"""ctrl_interface=DIR={WPA_CTRL_PATH} GROUP=netdev
update_config=1
country=US

network={{
    ssid="{ssid}"
    psk="{password}"
    key_mgmt=WPA-PSK # Explicitly set key management if needed
    # You might need 'scan_ssid=1' for hidden networks
}}
""")
            os.chmod(WPA_CONF_PATH, 0o600) # Set permissions -rw-------
            log.write(f"{time.ctime()}: Credentials written successfully.\n")
        except Exception as e:
            log.write(f"{time.ctime()}: CRITICAL - Failed to write credentials: {str(e)}\n")
            # Consider reverting to AP mode here or just exiting
            return # Stop the process

        # 2. Stop AP Services
        log.write(f"{time.ctime()}: Stopping AP services (hostapd, dnsmasq)...\n")
        run_command('systemctl stop hostapd', log)
        run_command('systemctl stop dnsmasq', log)

        # 3. Ensure wpa_supplicant is stopped before starting new instance
        log.write(f"{time.ctime()}: Ensuring wpa_supplicant is stopped...\n")
        run_command('pkill -f wpa_supplicant', log) # Kill any lingering process by name
        time.sleep(2) # Give time for process to terminate

        # 4. Reset wlan0 Interface
        log.write(f"{time.ctime()}: Resetting {WLAN_IF} interface...\n")
        run_command(f'ip link set {WLAN_IF} down', log)
        time.sleep(2) # Allow time for interface down
        run_command(f'ip link set {WLAN_IF} up', log)
        time.sleep(3) # Allow time for interface up

        # 5. Start wpa_supplicant
        log.write(f"{time.ctime()}: Starting wpa_supplicant...\n")
        wpa_cmd = f'/sbin/wpa_supplicant -B -i {WLAN_IF} -c {WPA_CONF_PATH} -C {WPA_CTRL_PATH}'
        if not run_command(wpa_cmd, log):
            log.write(f"{time.ctime()}: CRITICAL - wpa_supplicant failed to start. Check config and interface.\n")
            # Attempt to revert to AP mode as a fallback?
            log.write(f"{time.ctime()}: Attempting to restart AP mode as fallback...\n")
            run_command('systemctl start hostapd', log)
            run_command('systemctl start dnsmasq', log)
            return
        log.write(f"{time.ctime()}: wpa_supplicant process potentially started (check logs for errors).\n")

        # 6. Wait for Association
        log.write(f"{time.ctime()}: Waiting up to {ASSOCIATION_TIMEOUT}s for association with '{ssid}'...\n")
        associated = False
        use_wpa_cli = check_command_exists('wpa_cli')
        start_wait_time = time.time()

        while time.time() - start_wait_time < ASSOCIATION_TIMEOUT:
            time.sleep(2) # Check every 2 seconds
            status_output = ""
            wpa_state = ""

            if use_wpa_cli:
                cli_cmd = f'wpa_cli -i {WLAN_IF} status'
                try:
                    result = subprocess.run(cli_cmd, shell=True, capture_output=True, text=True, timeout=3)
                    status_output = result.stdout
                    if result.returncode == 0:
                        # Parse wpa_cli output
                        for line in status_output.splitlines():
                            if line.startswith('wpa_state='):
                                wpa_state = line.split('=')[1]
                                break
                        if wpa_state == 'COMPLETED':
                            associated = True
                            log.write(f"{time.ctime()}: Associated successfully (via wpa_cli status: {wpa_state}).\n")
                            break
                    else:
                         # wpa_cli might fail if supplicant isn't ready yet, don't log as hard error immediately
                         pass # Log below if still waiting
                except Exception as e:
                     log.write(f"{time.ctime()}: Warning - Error running wpa_cli: {e}\n")
                     use_wpa_cli = False # Fallback to iwconfig if wpa_cli persistently fails

            if not associated and not use_wpa_cli: # Fallback or primary check if no wpa_cli
                iw_cmd = f'iwconfig {WLAN_IF}'
                try:
                    result = subprocess.run(iw_cmd, shell=True, capture_output=True, text=True, timeout=3)
                    status_output = result.stdout
                    if result.returncode == 0 and f'ESSID:"{ssid}"' in status_output:
                         # Basic check, less reliable than wpa_state=COMPLETED
                         # Look for Link Quality as an indicator of actual connection
                         if 'Link Quality' in status_output and 'Signal level' in status_output:
                             associated = True
                             log.write(f"{time.ctime()}: Associated successfully (via iwconfig ESSID match and Link Quality found).\n")
                             break
                except Exception as e:
                    log.write(f"{time.ctime()}: Warning - Error running iwconfig: {e}\n")

            # Log status periodically
            elapsed_time = int(time.time() - start_wait_time)
            if elapsed_time > 0 and elapsed_time % 10 == 0: # Log roughly every 10 seconds
                 log.write(f"{time.ctime()}: Still waiting ({elapsed_time}s/{ASSOCIATION_TIMEOUT}s)... wpa_state='{wpa_state if use_wpa_cli else 'N/A'}'\n")
                 # Avoid logging full status output unless debugging is needed
                 # log.write(f"Debug Status Hint: {status_output.splitlines()[0] if status_output else 'No output'}\n")


        if not associated:
            log.write(f"{time.ctime()}: FAILED to associate with '{ssid}' after {ASSOCIATION_TIMEOUT}s. Check credentials/signal/config.\n")
            # Attempt reboot as a last resort
            log.write(f"{time.ctime()}: Rebooting due to association failure...\n")
            run_command('sync', log) # Sync filesystem before reboot
            run_command('reboot', log)
            return

        # 7. Obtain IP Address via DHCP
        log.write(f"{time.ctime()}: Association successful. Restarting dhcpcd to get IP...\n")
        if not run_command('systemctl restart dhcpcd', log, timeout=DHCP_TIMEOUT):
             log.write(f"{time.ctime()}: 'systemctl restart dhcpcd' command failed or timed out. Network might not come up.\n")
             # Proceed to verification anyway, it might recover
        else:
             log.write(f"{time.ctime()}: dhcpcd restart command issued. Waiting {DHCP_TIMEOUT}s for IP...\n")
        time.sleep(DHCP_TIMEOUT) # Wait for DHCP lease acquisition

        # 8. Verify Network Connection (IP, Gateway, DNS Ping)
        log.write(f"{time.ctime()}: Verifying network connectivity...\n")
        ip_addr = ""
        gateway = ""
        has_connectivity = False

        try:
            # Check for IP Address
            ip_cmd = f'ip -4 addr show {WLAN_IF} | grep "inet "'
            ip_result = subprocess.run(ip_cmd, shell=True, capture_output=True, text=True, timeout=5)
            if ip_result.returncode == 0 and ip_result.stdout:
                ip_addr = ip_result.stdout.split()[1].split('/')[0]
                log.write(f"{time.ctime()}: IP Address found: {ip_addr}\n")
            else:
                log.write(f"{time.ctime()}: FAILED to find IPv4 address for {WLAN_IF}.\n")

            # Check for Default Gateway
            route_cmd = f'ip route | grep default | grep {WLAN_IF}'
            route_result = subprocess.run(route_cmd, shell=True, capture_output=True, text=True, timeout=5)
            if route_result.returncode == 0 and route_result.stdout:
                gateway = route_result.stdout.split()[2]
                log.write(f"{time.ctime()}: Default Gateway found: {gateway}\n")
            else:
                 log.write(f"{time.ctime()}: FAILED to find default gateway via {WLAN_IF}.\n")

        except Exception as e:
             log.write(f"{time.ctime()}: Error checking IP/Gateway: {e}\n")

        if ip_addr and gateway:
            log.write(f"{time.ctime()}: Pinging gateway {gateway}...\n")
            if run_command(f'ping -c 1 -W {PING_TIMEOUT} {gateway}', log):
                log.write(f"{time.ctime()}: Gateway ping successful. Pinging external DNS 8.8.8.8...\n")
                # Use a reliable public DNS for external check
                if run_command(f'ping -c 1 -W {PING_TIMEOUT} 8.8.8.8', log):
                     log.write(f"{time.ctime()}: External ping successful. Network connection established!\n")
                     has_connectivity = True
                     # === SUCCESS ===
                     # Optional: Signal success (e.g., create a flag file)
                     try:
                         with open('/var/log/wifi_connected.flag', 'w') as flagfile:
                             flagfile.write(f"{time.ctime()}\nSSID: {ssid}\nIP: {ip_addr}\n")
                         log.write(f"{time.ctime()}: Success flag file created.\n")
                     except Exception as flag_err:
                          log.write(f"{time.ctime()}: Warning - Could not write success flag file: {flag_err}\n")
                     # =============
                else:
                     log.write(f"{time.ctime()}: FAILED to ping external DNS (8.8.8.8). Check DNS config (/etc/resolv.conf) or upstream firewall.\n")
            else:
                log.write(f"{time.ctime()}: FAILED to ping gateway ({gateway}). Check IP configuration, route, or local network issue.\n")
        else:
             log.write(f"{time.ctime()}: Verification failed: Missing IP address or Gateway.\n")

        # 9. Final Outcome / Fallback Reboot
        if has_connectivity:
            log.write(f"{time.ctime()}: === Switch to Client Mode Completed Successfully ===\n")
        else:
            log.write(f"{time.ctime()}: FAILED to establish full network connectivity.\n")
            log.write(f"{time.ctime()}: Rebooting as a final fallback measure...\n")
            run_command('sync', log) # Sync filesystem
            run_command('reboot', log)

        return # End of function

# --- Flask Routes ---

@app.route('/configure_wifi', methods=['POST'])
def configure_wifi():
    """
    API endpoint to receive Wi-Fi credentials and trigger the switch to client mode.
    Returns an immediate response indicating the process has started.
    """
    data = request.json
    if not data:
        return "Invalid input: No JSON data received", 400

    ssid = data.get('ssid')
    password = data.get('password')

    if not ssid or not password:
        return "Invalid input: 'ssid' and 'password' are required", 400

    # Log receipt before starting thread
    with open(LOG_FILE_PATH, 'a') as log:
         log.write(f"{time.ctime()}: Received configure_wifi request for SSID: {ssid}\n")

    # Start the potentially long-running network switch in a background thread
    thread = threading.Thread(target=switch_to_client_mode, args=(ssid, password), daemon=True)
    thread.start()

    # Return IMMEDIATE confirmation that the process has BEEN INITIATED.
    # The client (Flutter app) should NOT wait for this process to complete,
    # as the connection will drop when the AP stops.
    return "Configuration process initiated. The device will now attempt to connect to your network. Please switch your phone back to your regular Wi-Fi.", 200

# --- Main Execution ---

if __name__ == '__main__':
    # Make sure the log file directory exists (optional, good practice)
    try:
        os.makedirs(os.path.dirname(LOG_FILE_PATH), exist_ok=True)
    except Exception as e:
        print(f"Warning: Could not create log directory {os.path.dirname(LOG_FILE_PATH)}: {e}", file=sys.stderr)

    # Start the Flask web server
    print("Starting Wi-Fi configuration server on 0.0.0.0:5000...")
    # Use host='0.0.0.0' to be accessible from any device on the network
    # Use debug=False for production/deployment
    app.run(host='0.0.0.0', port=5000, debug=True)