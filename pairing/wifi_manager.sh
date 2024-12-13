#!/bin/bash

CONFIG_FILE="/etc/wpa_supplicant/wpa_supplicant.conf"

# Check if Wi-Fi is configured
if grep -q "network=" "$CONFIG_FILE"; then
    echo "Wi-Fi credentials found. Connecting..."
    sudo systemctl stop hostapd
    sudo systemctl stop dnsmasq
    sudo systemctl start wpa_supplicant
    sudo dhclient wlan0
else
    echo "No Wi-Fi configuration found. Starting Access Point..."
    sudo systemctl stop wpa_supplicant
    sudo systemctl start hostapd
    sudo systemctl start dnsmasq
fi


# Configure hostapd (e.g., /etc/hostapd/hostapd.conf):

# plaintext
# interface=wlan0
# ssid=Pi-Pairing
# hw_mode=g
# channel=6
# auth_algs=1
# wmm_enabled=0


# Configure dnsmasq (e.g., /etc/dnsmasq.conf):

# plaintext
# interface=wlan0
# dhcp-range=192.168.4.2,192.168.4.20,255.255.255.0,24h


#commands to run:
#sudo systemctl enable hostapd
#sudo systemctl enable dnsmasq


Run on Boot with systemd
Create a systemd service to execute the wifi_manager.sh script at boot.

Create a file: /etc/systemd/system/wifi_manager.service

# plaintext
# [Unit]
# Description=Wi-Fi Manager
# After=network.target

# [Service]
# ExecStart=/path/to/wifi_manager.sh
# Restart=always

# [Install]
# WantedBy=multi-user.target
# Enable the service:

# bash
# Copy code
# sudo systemctl enable wifi_manager.service