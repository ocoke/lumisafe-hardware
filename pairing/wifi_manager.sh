#!/bin/bash

LOG_FILE="/var/log/wifi_manager.log"
CONFIG_FILE="/etc/wpa_supplicant/wpa_supplicant.conf"
WLAN_IF="wlan0" # Use a variable for the interface

echo "$(date): wifi_manager.sh started" >> "$LOG_FILE"

# Ensure interface is up before doing anything
ip link set $WLAN_IF up
sleep 2 # Small delay to allow interface to settle

# Check Ethernet
if [ -e /sys/class/net/eth0/carrier ] && [ "$(cat /sys/class/net/eth0/carrier)" == "1" ]; then
    echo "$(date): Ethernet detected. Exiting." >> "$LOG_FILE"
    # Ensure AP is down if Ethernet is up
    systemctl stop hostapd >> "$LOG_FILE" 2>&1
    systemctl stop dnsmasq >> "$LOG_FILE" 2>&1
    exit 0
fi

# Check if already connected to Wi-Fi (more robust check)
# Check if wlan0 has an IP address associated with it
if ip addr show $WLAN_IF | grep -q "inet "; then
     # Extra check: Can we ping the gateway or an external IP?
     GATEWAY=$(ip route | grep default | grep $WLAN_IF | awk '{print $3}')
     if [ -n "$GATEWAY" ] && ping -c 1 -W 2 $GATEWAY > /dev/null 2>&1; then
         echo "$(date): Already connected to Wi-Fi with IP and gateway ping successful. Exiting." >> "$LOG_FILE"
         exit 0
     else
         echo "$(date): Has IP but cannot ping gateway. Proceeding to check config/start AP." >> "$LOG_FILE"
     fi
fi

# Check if Wi-Fi credentials exist
if [ -f "$CONFIG_FILE" ] && grep -q "network=" "$CONFIG_FILE"; then
    echo "$(date): Wi-Fi config found. Attempting connection..." >> "$LOG_FILE"
    # Ensure AP services are stopped
    systemctl stop hostapd >> "$LOG_FILE" 2>&1
    systemctl stop dnsmasq >> "$LOG_FILE" 2>&1
    # Kill any lingering wpa_supplicant process first
    pkill -f "wpa_supplicant -B -i $WLAN_IF" >> "$LOG_FILE" 2>&1
    sleep 1
    # Start wpa_supplicant (use the same command as your python script for consistency)
    if /sbin/wpa_supplicant -B -i $WLAN_IF -c $CONFIG_FILE -C /var/run/wpa_supplicant >> "$LOG_FILE" 2>&1; then
        echo "$(date): wpa_supplicant started. Waiting for connection..." >> "$LOG_FILE"
        # Wait and request IP via dhcpcd (preferred)
        sleep 10 # Increased wait time
        dhcpcd -n $WLAN_IF >> "$LOG_FILE" 2>&1 # Force new lease attempt
        sleep 5
        # Check connection again
        if ip addr show $WLAN_IF | grep -q "inet "; then
             GATEWAY=$(ip route | grep default | grep $WLAN_IF | awk '{print $3}')
             if [ -n "$GATEWAY" ] && ping -c 1 -W 2 $GATEWAY > /dev/null 2>&1; then
                 echo "$(date): Successfully connected to Wi-Fi via script. Exiting." >> "$LOG_FILE"
                 exit 0
             else
                  echo "$(date): Connected but no gateway ping. Proceeding to start AP." >> "$LOG_FILE"
                  pkill -f "wpa_supplicant -B -i $WLAN_IF" >> "$LOG_FILE" 2>&1 # Kill supplicant before starting AP
             fi
        else
            echo "$(date): Failed to get IP via script. Proceeding to start AP." >> "$LOG_FILE"
            pkill -f "wpa_supplicant -B -i $WLAN_IF" >> "$LOG_FILE" 2>&1 # Kill supplicant before starting AP
        fi
    else
        echo "$(date): Failed to start wpa_supplicant via script. Proceeding to start AP." >> "$LOG_FILE"
    fi
fi

# Fallback: Start Access Point Mode
echo "$(date): No connection. Starting Access Point..." >> "$LOG_FILE"
# Ensure wpa_supplicant is stopped
systemctl stop wpa_supplicant >> "$LOG_FILE" 2>&1 # Attempt service stop too
pkill -f "wpa_supplicant -B -i $WLAN_IF" >> "$LOG_FILE" 2>&1
sleep 1
# Start AP services
systemctl start hostapd >> "$LOG_FILE" 2>&1
if [ $? -ne 0 ]; then
    echo "$(date): Failed to start hostapd!" >> "$LOG_FILE"
fi
systemctl start dnsmasq >> "$LOG_FILE" 2>&1
 if [ $? -ne 0 ]; then
    echo "$(date): Failed to start dnsmasq!" >> "$LOG_FILE"
fi
echo "$(date): AP services started." >> "$LOG_FILE"

exit 0