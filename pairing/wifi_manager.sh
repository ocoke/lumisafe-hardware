#!/bin/bash

#!/bin/bash

CONFIG_FILE="/etc/wpa_supplicant/wpa_supplicant.conf"

# Check if Ethernet is connected
if [ "$(cat /sys/class/net/eth0/carrier)" == "1" ]; then
    echo "Ethernet detected. Skipping Wi-Fi configuration."
    exit 0
fi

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
#           V
#           V
#           V
#           V
# plaintext
# interface=wlan0
# ssid=Pi-Pairing
# hw_mode=g
# channel=6
# auth_algs=1
# wmm_enabled=0

#----------------------------------------------------------------------------

# Configure dnsmasq (e.g., /etc/dnsmasq.conf):
#           V
#           V
#           V
#           V
# interface=wlan0
# dhcp-range=192.168.4.2,192.168.4.20,255.255.255.0,24h


#commands to run:
#sudo systemctl enable hostapd
#sudo systemctl enable dnsmasq

#----------------------------------------------------------------------------

# Run on Boot with systemd
# Create a systemd service to execute the wifi_manager.sh script at boot.


# Create a file: /etc/systemd/system/wifi_manager.service
#           V
#           V
#           V
#           V

# [Unit]
# Description=Wi-Fi Manager
# After=network.target

# [Service]
# ExecStart=/path/to/wifi_manager.sh
# Restart=always

# [Install]
# WantedBy=multi-user.target

# Enable the service:

# sudo systemctl enable wifi_manager.service

#----------------------------------------------------------------------------

# sudo nano /etc/systemd/system/mjpg-streamer.service
#           V
#           V
#           V
#           V

# [Unit]
# Description=MJPG Streamer for Arducam ToF
# After=network.target

# [Service]
# ExecStart=/usr/local/bin/mjpg_streamer -i "input_uvc.so -d /dev/video0 -r 640x480 -f 30" -o "output_http.so -w /opt/mjpg-streamer/mjpg-streamer-experimental/www"
# Restart=always
# User=pi
# Group=pi

# [Install]
# WantedBy=multi-user.target

# Enable and Start the Service
#           V
#           V
#           V
#           V

# sudo systemctl enable mjpg-streamer.service
# sudo systemctl start mjpg-streamer.service