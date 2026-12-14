#ifndef WIFI_COMM_H
#define WIFI_COMM_H

#include <Arduino.h>

void initWiFi();
bool sendUDP(const String &data);

#endif