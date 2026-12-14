#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include "imu.h"

// ESP32-S3 I2C Pins for MPU6050
#define I2C_SDA 8
#define I2C_SCL 9

Adafruit_MPU6050 mpu;

float accelOffsetX = 0, accelOffsetY = 0, accelOffsetZ = 0;
float gyroOffsetX  = 0, gyroOffsetY  = 0, gyroOffsetZ  = 0;

void calibrateMPU6050() {
  const int samples = 500;
  float axSum = 0, aySum = 0, azSum = 0;
  float gxSum = 0, gySum = 0, gzSum = 0;

  Serial.println("\n================================");
  Serial.println("MPU6050 CALIBRATION (ESP32-S3)");
  Serial.println("Keep sensor COMPLETELY STILL...");
  Serial.println("================================");
  delay(1000);

  for (int i = 0; i < samples; i++) {
    sensors_event_t a, g, temp;
    mpu.getEvent(&a, &g, &temp);
    axSum += a.acceleration.x;
    aySum += a.acceleration.y;
    azSum += a.acceleration.z;
    gxSum += g.gyro.x;
    gySum += g.gyro.y;
    gzSum += g.gyro.z;
    delay(4);
  }

  accelOffsetX = axSum / samples;
  accelOffsetY = aySum / samples;
  accelOffsetZ = (azSum / samples) - 9.80665f;
  gyroOffsetX  = gxSum / samples;
  gyroOffsetY  = gySum / samples;
  gyroOffsetZ  = gzSum / samples;

  Serial.println("Calibration complete!");
}

void initIMU() {
  Wire.begin(I2C_SDA, I2C_SCL);

  if (!mpu.begin()) {
    Serial.println("ERROR: Failed to find MPU6050 on SDA=GPIO8, SCL=GPIO9!");
    while (true) {
      delay(100);
    }
  }

  Serial.println("MPU6050 Found on ESP32-S3!");
  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
  mpu.setGyroRange(MPU6050_RANGE_500_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_44_HZ);
  delay(100);

  calibrateMPU6050();
  Serial.println("IMU ready.");
}

ImuSample readIMU() {
  sensors_event_t a, g, temp;
  mpu.getEvent(&a, &g, &temp);

  ImuSample s;
  s.ax = a.acceleration.x - accelOffsetX;
  s.ay = a.acceleration.y - accelOffsetY;
  s.az = a.acceleration.z - accelOffsetZ;
  s.gx = g.gyro.x - gyroOffsetX;
  s.gy = g.gyro.y - gyroOffsetY;
  s.gz = g.gyro.z - gyroOffsetZ;
  return s;
}
