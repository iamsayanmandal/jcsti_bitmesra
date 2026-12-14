
#include <Arduino.h>
#include "imu.h"
#include "wifiComm.h"

#define SAMPLE_RATE_HZ 50
#define SAMPLE_INTERVAL_MS (1000 / SAMPLE_RATE_HZ)
#define SAMPLES_PER_FRAME 50
#define SAMPLES_PER_PACKET 10

#define blueLed 2
#define GSR_PIN 34

unsigned long lastSampleTime = 0;
unsigned long frameNumber = 0;

String frameBuffer;
int sampleCount = 0;

void sendFrame() {
    const int totalPackets =
        (sampleCount + SAMPLES_PER_PACKET - 1) / SAMPLES_PER_PACKET;

    int lineStart = 0;
    int packetIndex = 0;
    int samplesInPacket = 0;

    String packet;
    packet.reserve(1400);

    while (lineStart < frameBuffer.length()) {
        int lineEnd = frameBuffer.indexOf('\n', lineStart);

        if (lineEnd < 0) {
            lineEnd = frameBuffer.length();
        }

        String sample = frameBuffer.substring(lineStart, lineEnd);
        lineStart = lineEnd + 1;

        if (sample.length() == 0) {
            continue;
        }

        packet += sample;
        packet += '\n';
        samplesInPacket++;

        if (samplesInPacket >= SAMPLES_PER_PACKET ||
            lineStart >= frameBuffer.length()) {

            String datagram = "FRAME,";
            datagram += frameNumber;
            datagram += ",";
            datagram += sampleCount;
            datagram += ",";
            datagram += packetIndex;
            datagram += ",";
            datagram += totalPackets;
            datagram += "\n";
            datagram += packet;

            if (!sendUDP(datagram)) {
                Serial.printf(
                    "UDP send failed: frame %lu, packet %d\n",
                    frameNumber, packetIndex
                );
            }

            packetIndex++;
            samplesInPacket = 0;
            packet = "";

            // delay(5);
        }
    }

    Serial.printf(
        "Frame %lu | Samples: %d | Packets: %d\n",
        frameNumber, sampleCount, totalPackets
    );
}

void setup() {
    Serial.begin(115200);

    pinMode(blueLed, OUTPUT);
    pinMode(GSR_PIN, INPUT);

    analogReadResolution(12);  // ADC range: 0–4095

    delay(1000);

    Serial.println("\n================================");
    Serial.println("    GSR & Motion Tracker");
    Serial.println("================================");

    initIMU();
    initWiFi();

    frameBuffer.reserve(7000);
    lastSampleTime = millis();

    Serial.println("Sample rate: 50 Hz");
    Serial.println("Samples/frame: 50");
    Serial.println("Samples/UDP packet: 10");
    Serial.println("GSR pin: GPIO 34");
    Serial.println("Starting collection...\n");
}

void loop() {
    unsigned long now = millis();

    if (now - lastSampleTime >= SAMPLE_INTERVAL_MS) {
        lastSampleTime += SAMPLE_INTERVAL_MS;

        // Read IMU data
        String sample = readIMU();

        // Read GSR analog value (0–4095)
        int gsrValue = analogRead(GSR_PIN);

        // Append GSR as the ninth field
        sample += ",";
        sample += String(gsrValue);

        // Store complete sample
        frameBuffer += sample;
        frameBuffer += '\n';

        sampleCount++;

        if (sampleCount >= SAMPLES_PER_FRAME) {
            digitalWrite(blueLed, HIGH);

            frameNumber++;
            sendFrame();

            frameBuffer = "";
            sampleCount = 0;

            digitalWrite(blueLed, LOW);
        }
    }
}
