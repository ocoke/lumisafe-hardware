#!/bin/bash

CONFIG_FILE="/etc/wpa_supplicant/wpa_supplicant.conf"

# Check Ethernet
if [ -e /sys/class/net/eth0/carrier ] && [ "$(cat /sys/class/net/eth0/carrier)" == "1" ]; then
    echo "Ethernet detected. Skipping Wi-Fi setup."
    exit 0
fi

# Check if Wi-Fi credentials exist and networks are available
if [ -f "$CONFIG_FILE" ] && grep -q "network=" "$CONFIG_FILE"; then
    echo "Wi-Fi credentials found. Scanning for networks..."
    # Scan for Wi-Fi networks
    sudo iwlist wlan0 scan > /dev/null 2>&1
    if [ $? -eq 0 ]; then
        # Attempt to connect
        sudo systemctl stop hostapd
        sudo systemctl stop dnsmasq
        sudo systemctl start wpa_supplicant
        sudo dhclient wlan0
        # Wait briefly and check if connected
        sleep 5
        if iwconfig wlan0 | grep -q "ESSID"; then
            echo "Connected to Wi-Fi."
            exit 0
        fi
    fi
fi

# No Ethernet or Wi-Fi found, start AP
echo "No connections found. Starting Access Point..."
sudo systemctl stop wpa_supplicant
sudo systemctl start hostapd
sudo systemctl start dnsmasq
