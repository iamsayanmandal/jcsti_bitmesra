#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <WiFiManager.h>

#include "wifiComm.h"

const uint16_t UDP_PORT = 5000;

// Timeout settings
const uint16_t WIFI_CONNECT_TIMEOUT_S = 15;   // Max time to try saved Wi-Fi
const uint16_t PORTAL_TIMEOUT_S       = 180;  // Max time to keep SafeNet-Setup AP open (3 min)
const unsigned long DISCOVER_TIMEOUT_MS = 30000; // Max time to search for server (30 sec)

IPAddress serverIP;
bool serverFound = false;

WiFiUDP udp;

bool discoverServer() {
    Serial.println("Searching for SafeNet server...");
    char reply[32];
    unsigned long discoverStart = millis();

    while (!serverFound) {
        // Abort if discovery times out or Wi-Fi drops
        if (millis() - discoverStart >= DISCOVER_TIMEOUT_MS) {
            Serial.println("\nServer discovery timed out.");
            return false;
        }
        if (WiFi.status() != WL_CONNECTED) {
            Serial.println("\nWi-Fi disconnected during discovery.");
            return false;
        }

        // Broadcast discovery ping
        udp.beginPacket(WiFi.broadcastIP(), UDP_PORT);
        udp.print("DISCOVER_SAFENET");
        udp.endPacket();

        // Wait up to 1 second for a reply
        unsigned long pingStart = millis();
        while (millis() - pingStart < 1000) {
            int packetSize = udp.parsePacket();
            if (packetSize > 0) {
                int len = udp.read(reply, sizeof(reply) - 1);
                reply[len] = '\0';
                if (String(reply) == "SAFENET_OK") {
                    serverIP = udp.remoteIP();
                    serverFound = true;
                    Serial.print("\nServer found at: ");
                    Serial.println(serverIP);
                    return true;
                }
            }
            delay(10);
        }
        Serial.print(".");
    }
    return true;
}

void initWiFi() {
    Serial.println("\nStarting WiFiManager...");
    WiFi.mode(WIFI_STA);

    WiFiManager wm;
    wm.setConnectTimeout(WIFI_CONNECT_TIMEOUT_S);
    wm.setConfigPortalTimeout(PORTAL_TIMEOUT_S);

    // Optional: uncomment to wipe saved Wi-Fi credentials on boot
    // wm.resetSettings();

    bool connected = wm.autoConnect("SafeNet-Setup");

    if (!connected) {
        Serial.println("Wi-Fi/Portal timed out. Restarting ESP32...");
        delay(2000);
        ESP.restart();
    }

    Serial.println("\nWiFi connected!");
    Serial.print("ESP32 IP: ");
    Serial.println(WiFi.localIP());

    udp.begin(UDP_PORT);

    if (!discoverServer()) {
        Serial.println("Restarting ESP32 to retry...");
        delay(2000);
        ESP.restart();
    }

    Serial.println("UDP ready.");
}

bool sendUDP(const String &data) {
    if (WiFi.status() != WL_CONNECTED || !serverFound) {
        return false;
    }

    udp.beginPacket(serverIP, UDP_PORT);
    udp.print(data);
    return udp.endPacket() == 1;
}