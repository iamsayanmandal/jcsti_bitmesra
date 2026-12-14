/*
 * VitalGuard-AI | ESP32-S3 On-Device Dual TinyML Firmware
 * ------------------------------------------------------
 * Hardware:
 *   - ESP32-S3 (8MB / 16MB)
 *   - MPU6050 on I2C: SDA = GPIO 8, SCL = GPIO 9
 *   - Optional LED/Buzzer alert pin: GPIO 5
 *
 * Arduino IDE Settings:
 *   - Board: ESP32S3 Dev Module
 *   - USB CDC On Boot: Enabled
 *   - Flash Size: 8MB (or 16MB for N16R8)
 *   - PSRAM: OPI PSRAM (if R8) or Disabled
 *
 * Required Arduino Libraries (Library Manager):
 *   1. Adafruit MPU6050
 *   2. Adafruit Unified Sensor
 *   3. Chirale_TensorFlowLite
 */

#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <WiFiUdp.h>
#include <math.h>
#include <string.h>
#include <ctype.h>

#if __has_include(<Chirale_TensorFlowLite.h>)
  #include <Chirale_TensorFlowLite.h>
#elif __has_include(<TensorFlowLite.h>)
  #include <TensorFlowLite.h>
#elif __has_include(<TensorFlowLite_ESP32.h>)
  #include <TensorFlowLite_ESP32.h>
#else
  #error "Install Chirale_TensorFlowLite from Arduino Library Manager!"
#endif
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "imu.h"
#include "motion_model_data.h"
#include "nlp_model_data.h"
#include "ranchi_zones.h"

// ---------------------- Wi-Fi & Pins ----------------------
const char* AP_SSID = "VitalGuard-S3";
const char* AP_PASS = "12345678";
const uint16_t GPS_UDP_PORT = 5001;

#define ALERT_PIN 5
#define SAMPLE_RATE_HZ 50
#define SAMPLE_INTERVAL_MS (1000 / SAMPLE_RATE_HZ)
#define WINDOW_SIZE 100
#define STEP_SIZE 50
#define FEATURE_COUNT 6

// ---------------------- Activity & Zone Labels ----------------------
const char* ACTIVITY_LABELS[6] = {
  "Falling", "Sitting", "Sleeping", "Standing", "Still", "Walking"
};
const char* ZONE_LABELS[3] = { "GREEN", "YELLOW", "RED" };

// ---------------------- TinyML Interpreters ----------------------
constexpr int kMotionArenaSize = 72 * 1024;
constexpr int kNlpArenaSize    = 16 * 1024;
alignas(16) uint8_t motionArena[kMotionArenaSize];
alignas(16) uint8_t nlpArena[kNlpArenaSize];

tflite::AllOpsResolver resolver;
tflite::MicroInterpreter* motionInterpreter = nullptr;
tflite::MicroInterpreter* nlpInterpreter    = nullptr;
TfLiteTensor* motionInput  = nullptr;
TfLiteTensor* motionOutput = nullptr;
TfLiteTensor* nlpInput     = nullptr;
TfLiteTensor* nlpOutput    = nullptr;

// ---------------------- Sliding Window & State ----------------------
float windowBuffer[WINDOW_SIZE][FEATURE_COUNT];
int sampleCount = 0;
unsigned long lastSampleTime = 0;

String currentActivity = "Warming up...";
float  currentActConf  = 0.0f;

double currentLat = 23.428758;  // Default: BIT Mesra
double currentLng = 85.423614;
bool   gpsReceived = false;

String currentAreaName = "BIT Mesra";
String currentZone     = "GREEN";
float  currentZoneConf = 0.0f;

// ---------------------- Parent Custom Zones (RAM) ----------------------
#define MAX_CUSTOM_ZONES 20
struct CustomZone {
  char name[48];
  double lat;
  double lng;
  float radius_m;
  char description[144];
  int zone_id;
  float conf;
};
CustomZone customZones[MAX_CUSTOM_ZONES];
int customZoneCount = 0;

WebServer server(80);
WiFiUDP gpsUdp;

// ---------------------- Haversine Distance ----------------------
double haversineMeters(double lat1, double lon1, double lat2, double lon2) {
  const double R = 6371000.0;
  double p1 = radians(lat1), p2 = radians(lat2);
  double dp = radians(lat2 - lat1);
  double dl = radians(lon2 - lon1);
  double a = sin(dp / 2.0) * sin(dp / 2.0) +
             cos(p1) * cos(p2) * sin(dl / 2.0) * sin(dl / 2.0);
  return 2.0 * R * atan2(sqrt(a), sqrt(1.0 - a));
}

// ---------------------- On-Device TinyML NLP ----------------------
int classifyZoneText(const char* text, float* outConf) {
  for (int i = 0; i < NLP_VOCAB_SIZE; i++) {
    nlpInput->data.f[i] = 0.0f;
  }

  // Extract lowercase [a-z]+ tokens and match against NLP_VOCAB
  char token[40];
  int tLen = 0;
  for (int i = 0; ; i++) {
    char c = text[i];
    if (isalpha((unsigned char)c)) {
      if (tLen < 39) token[tLen++] = (char)tolower((unsigned char)c);
    } else {
      if (tLen > 0) {
        token[tLen] = '\0';
        for (int v = 0; v < NLP_VOCAB_SIZE; v++) {
          if (strcmp(token, NLP_VOCAB[v]) == 0) {
            nlpInput->data.f[v] = 1.0f;
            break;
          }
        }
        tLen = 0;
      }
      if (c == '\0') break;
    }
  }

  if (nlpInterpreter->Invoke() != kTfLiteOk) {
    *outConf = 0.0f;
    return 1; // Default Yellow on error
  }

  int bestIdx = 0;
  float bestProb = nlpOutput->data.f[0];
  for (int i = 1; i < 3; i++) {
    if (nlpOutput->data.f[i] > bestProb) {
      bestProb = nlpOutput->data.f[i];
      bestIdx = i;
    }
  }
  *outConf = bestProb * 100.0f;
  return bestIdx;
}

void evaluateCurrentLocation() {
  double bestDist = 1e9;
  String bestName = "Unknown Area";
  const char* bestDesc = "moderate residential area";
  int customIdx = -1;

  // 1. Check Parent Custom Zones first
  for (int i = 0; i < customZoneCount; i++) {
    double d = haversineMeters(currentLat, currentLng, customZones[i].lat, customZones[i].lng);
    if (d <= customZones[i].radius_m && d < bestDist) {
      bestDist = d;
      bestName = String(customZones[i].name) + " (Parent)";
      bestDesc = customZones[i].description;
      customIdx = i;
    }
  }

  // 2. Check Ranchi OpenStreetMap Zones in Flash
  if (customIdx < 0) {
    for (int i = 0; i < RANCHI_ZONE_COUNT; i++) {
      double d = haversineMeters(currentLat, currentLng, RANCHI_ZONES[i].lat, RANCHI_ZONES[i].lng);
      if (d <= RANCHI_ZONES[i].radius_m && d < bestDist) {
        bestDist = d;
        bestName = RANCHI_ZONES[i].name;
        bestDesc = RANCHI_ZONES[i].description;
      }
    }
  }

  float conf = 0.0f;
  int zoneId = classifyZoneText(bestDesc, &conf);

  currentAreaName = (bestDist < 1e8) ? bestName : "Outside Known Zones";
  currentZone     = ZONE_LABELS[zoneId];
  currentZoneConf = conf;
}

// ---------------------- On-Device TinyML Motion ----------------------
void runMotionInference() {
  for (int t = 0; t < WINDOW_SIZE; t++) {
    for (int c = 0; c < FEATURE_COUNT; c++) {
      float scaled = (windowBuffer[t][c] - MOTION_SCALER_MEAN[c]) / MOTION_SCALER_STD[c];
      motionInput->data.f[t * FEATURE_COUNT + c] = scaled;
    }
  }

  if (motionInterpreter->Invoke() != kTfLiteOk) {
    Serial.println("Motion Invoke failed!");
    return;
  }

  int bestIdx = 0;
  float bestProb = motionOutput->data.f[0];
  for (int i = 1; i < 6; i++) {
    if (motionOutput->data.f[i] > bestProb) {
      bestProb = motionOutput->data.f[i];
      bestIdx = i;
    }
  }

  currentActivity = ACTIVITY_LABELS[bestIdx];
  currentActConf  = bestProb * 100.0f;

  bool danger = (currentActivity == "Falling" && currentActConf >= 70.0f) ||
                (currentZone == "RED");
  digitalWrite(ALERT_PIN, danger ? HIGH : LOW);

  Serial.printf(
    "[AI] Activity: %-8s (%.1f%%) | Zone: %-6s (%.1f%%) @ %s (%.5f, %.5f)\n",
    currentActivity.c_str(), currentActConf,
    currentZone.c_str(), currentZoneConf,
    currentAreaName.c_str(), currentLat, currentLng
  );
}

// ---------------------- Web Dashboard & Parent API ----------------------
void handleRoot() {
  bool alert = (currentActivity == "Falling" && currentActConf >= 70.0f) || (currentZone == "RED");
  String bg = alert ? "#ffe5e5" : "#f4f7fb";
  String html = "<!DOCTYPE html><html><head><meta name='viewport' content='width=device-width,initial-scale=1'>"
    "<meta http-equiv='refresh' content='2'>"
    "<title>VitalGuard-S3</title><style>body{font-family:sans-serif;background:" + bg + ";padding:16px;max-width:600px;margin:auto}"
    ".card{background:#fff;padding:14px;border-radius:10px;margin-bottom:12px;box-shadow:0 2px 6px rgba(0,0,0,.08)}"
    "button,input{padding:8px;margin:4px 0;width:100%;box-sizing:border-box}"
    ".red{color:#c00;font-weight:bold}.green{color:#080;font-weight:bold}</style></head><body>";

  html += "<h2>VitalGuard-AI (ESP32-S3 On-Device)</h2>";
  if (alert) {
    html += "<div class='card' style='background:#c00;color:#fff'><b>EMERGENCY ALERT!</b> "
            "Activity: " + currentActivity + " | Zone: " + currentZone + "</div>";
  }

  html += "<div class='card'><b>Activity (TinyML Motion):</b> " + currentActivity +
          " (" + String(currentActConf, 1) + "%)<br>"
          "<b>Zone (TinyML NLP):</b> " + currentZone + " (" + String(currentZoneConf, 1) + "%)<br>"
          "<b>Nearest Area:</b> " + currentAreaName + "<br>"
          "<b>GPS:</b> " + String(currentLat, 6) + ", " + String(currentLng, 6) + "</div>";

  html += "<div class='card'><b>Test Ranchi Locations (1-Click GPS):</b>"
          "<form action='/gps' method='get'>"
          "<button name='preset' value='mesra'>BIT Mesra (Green)</button>"
          "<button name='preset' value='park'>BIT Park (Yellow)</button>"
          "<button name='preset' value='ring'>Ranchi Ring Road (Red)</button>"
          "<button name='preset' value='kanke'>Kanke Dam (Red)</button></form></div>";

  html += "<div class='card'><b>Parents: Define Custom Zone (On-Device NLP)</b>"
          "<form action='/add_zone' method='post'>"
          "Name:<input name='name' placeholder='e.g. Isolated Highway' required>"
          "Lat:<input name='lat' value='" + String(currentLat, 6) + "' required>"
          "Lng:<input name='lng' value='" + String(currentLng, 6) + "' required>"
          "Radius (m):<input name='rad' value='300' required>"
          "Description:<input name='desc' placeholder='dark empty road, no street lights, unsafe' required>"
          "<button type='submit'>Save & Classify with TinyML NLP</button></form></div>";

  html += "</body></html>";
  server.send(200, "text/html", html);
}

void handleGps() {
  if (server.hasArg("preset")) {
    String p = server.arg("preset");
    if (p == "mesra")      { currentLat = 23.428758; currentLng = 85.423614; }
    else if (p == "park")  { currentLat = 23.415002; currentLng = 85.442667; }
    else if (p == "ring")  { currentLat = 23.444470; currentLng = 85.416538; }
    else if (p == "kanke") { currentLat = 23.405078; currentLng = 85.305015; }
    gpsReceived = true;
    evaluateCurrentLocation();
  } else if (server.hasArg("lat") && server.hasArg("lng")) {
    currentLat = server.arg("lat").toDouble();
    currentLng = server.arg("lng").toDouble();
    gpsReceived = true;
    evaluateCurrentLocation();
  }
  server.sendHeader("Location", "/");
  server.send(302, "text/plain", "Updated");
}

void handleAddZone() {
  if (customZoneCount < MAX_CUSTOM_ZONES && server.hasArg("name") && server.hasArg("desc")) {
    CustomZone& z = customZones[customZoneCount];
    strncpy(z.name, server.arg("name").c_str(), 47); z.name[47] = '\0';
    z.lat = server.arg("lat").toDouble();
    z.lng = server.arg("lng").toDouble();
    z.radius_m = server.arg("rad").toFloat();
    strncpy(z.description, server.arg("desc").c_str(), 143); z.description[143] = '\0';
    z.zone_id = classifyZoneText(z.description, &z.conf);
    customZoneCount++;

    Serial.printf("[PARENT ZONE ADDED] %s -> TinyML NLP: %s (%.1f%%)\n",
                  z.name, ZONE_LABELS[z.zone_id], z.conf);
    evaluateCurrentLocation();
  }
  server.sendHeader("Location", "/");
  server.send(302, "text/plain", "Saved");
}

// ---------------------- Setup & Loop ----------------------
bool initTinyML() {
  const tflite::Model* mModel = tflite::GetModel(motion_model_tflite);
  const tflite::Model* nModel = tflite::GetModel(nlp_model_tflite);
  if (mModel->version() != TFLITE_SCHEMA_VERSION || nModel->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("ERROR: TFLite schema version mismatch!");
    return false;
  }

  static tflite::MicroInterpreter staticMotionInterp(mModel, resolver, motionArena, kMotionArenaSize);
  static tflite::MicroInterpreter staticNlpInterp(nModel, resolver, nlpArena, kNlpArenaSize);
  motionInterpreter = &staticMotionInterp;
  nlpInterpreter    = &staticNlpInterp;

  if (motionInterpreter->AllocateTensors() != kTfLiteOk ||
      nlpInterpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("ERROR: AllocateTensors() failed!");
    return false;
  }

  motionInput  = motionInterpreter->input(0);
  motionOutput = motionInterpreter->output(0);
  nlpInput     = nlpInterpreter->input(0);
  nlpOutput    = nlpInterpreter->output(0);
  return true;
}

void checkSerialAndUdpInputs() {
  // Serial test commands:
  //   GPS 23.444470,85.416538
  //   NLP dark isolated highway no lights
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    if (cmd.startsWith("GPS ")) {
      int comma = cmd.indexOf(',');
      if (comma > 4) {
        currentLat = cmd.substring(4, comma).toDouble();
        currentLng = cmd.substring(comma + 1).toDouble();
        evaluateCurrentLocation();
      }
    } else if (cmd.startsWith("NLP ")) {
      float conf = 0;
      int cls = classifyZoneText(cmd.substring(4).c_str(), &conf);
      Serial.printf("[SERIAL NLP TEST] '%s' -> %s (%.1f%%)\n",
                    cmd.substring(4).c_str(), ZONE_LABELS[cls], conf);
    }
  }

  // UDP GPS listener on port 5001 ("lat,lng")
  int pkt = gpsUdp.parsePacket();
  if (pkt > 0) {
    char buf[96];
    int len = gpsUdp.read(buf, sizeof(buf) - 1);
    buf[len] = '\0';
    String s(buf);
    int comma = s.indexOf(',');
    if (comma > 0) {
      currentLat = s.substring(0, comma).toDouble();
      currentLng = s.substring(comma + 1).toDouble();
      gpsReceived = true;
      evaluateCurrentLocation();
    }
  }
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  pinMode(ALERT_PIN, OUTPUT);
  digitalWrite(ALERT_PIN, LOW);

  Serial.println("\n=== VitalGuard-AI ESP32-S3 (Dual TinyML) ===");
  initIMU();

  if (!initTinyML()) {
    Serial.println("TinyML init failed! Halting.");
    while (true) delay(1000);
  }
  Serial.println("Both TinyML models (Motion + NLP) loaded!");

  WiFi.mode(WIFI_AP);
  WiFi.softAP(AP_SSID, AP_PASS);
  Serial.print("Wi-Fi Hotspot: "); Serial.print(AP_SSID);
  Serial.print(" | Password: "); Serial.println(AP_PASS);
  Serial.print("Open in Phone Browser: http://");
  Serial.println(WiFi.softAPIP());

  server.on("/", handleRoot);
  server.on("/gps", handleGps);
  server.on("/add_zone", HTTP_POST, handleAddZone);
  server.begin();
  gpsUdp.begin(GPS_UDP_PORT);

  evaluateCurrentLocation();
  lastSampleTime = millis();
}

void loop() {
  server.handleClient();
  checkSerialAndUdpInputs();

  unsigned long now = millis();
  if (now - lastSampleTime >= SAMPLE_INTERVAL_MS) {
    lastSampleTime += SAMPLE_INTERVAL_MS;
    ImuSample s = readIMU();

    if (sampleCount < WINDOW_SIZE) {
      windowBuffer[sampleCount][0] = s.ax;
      windowBuffer[sampleCount][1] = s.ay;
      windowBuffer[sampleCount][2] = s.az;
      windowBuffer[sampleCount][3] = s.gx;
      windowBuffer[sampleCount][4] = s.gy;
      windowBuffer[sampleCount][5] = s.gz;
      sampleCount++;
    }

    if (sampleCount == WINDOW_SIZE) {
      runMotionInference();
      // Shift buffer by STEP_SIZE (50 samples = 1 second sliding window)
      memmove(&windowBuffer[0][0],
              &windowBuffer[STEP_SIZE][0],
              (WINDOW_SIZE - STEP_SIZE) * FEATURE_COUNT * sizeof(float));
      sampleCount = WINDOW_SIZE - STEP_SIZE;
    }
  }
}
