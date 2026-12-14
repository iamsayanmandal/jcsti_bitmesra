#include <Arduino.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <stdio.h>

#include "imu.h"

Adafruit_MPU6050 mpu;

float accelOffsetX = 0;
float accelOffsetY = 0;
float accelOffsetZ = 0;

float gyroOffsetX = 0;
float gyroOffsetY = 0;
float gyroOffsetZ = 0;


void calibrateMPU6050() {

    const int samples = 500;

    float axSum = 0, aySum = 0, azSum = 0;
    float gxSum = 0, gySum = 0, gzSum = 0;

    Serial.println();
    Serial.println("================================");
    Serial.println("MPU6050 CALIBRATION");
    Serial.println("Keep sensor COMPLETELY STILL");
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
    accelOffsetZ = (azSum / samples) - 9.80665;

    gyroOffsetX = gxSum / samples;
    gyroOffsetY = gySum / samples;
    gyroOffsetZ = gzSum / samples;

    Serial.println("Calibration complete!");
}


void initIMU() {

    if (!mpu.begin()) {

        Serial.println("Failed to find MPU6050!");

        while (true) {
            delay(10);
        }
    }

    Serial.println("MPU6050 Found!");

    // Keep wide dynamic range
    mpu.setAccelerometerRange(
        MPU6050_RANGE_8_G
    );

    mpu.setGyroRange(
        MPU6050_RANGE_500_DEG
    );

    // Higher bandwidth for motion data
    mpu.setFilterBandwidth(
        MPU6050_BAND_44_HZ
    );

    delay(100);

    calibrateMPU6050();

    Serial.println("IMU ready.");
}


String readIMU() {

    sensors_event_t a, g, temp;

    mpu.getEvent(
        &a,
        &g,
        &temp
    );

    float ax =
        a.acceleration.x -
        accelOffsetX;

    float ay =
        a.acceleration.y -
        accelOffsetY;

    float az =
        a.acceleration.z -
        accelOffsetZ;

    float gx =
        g.gyro.x -
        gyroOffsetX;

    float gy =
        g.gyro.y -
        gyroOffsetY;

    float gz =
        g.gyro.z -
        gyroOffsetZ;

    char buffer[128];

    snprintf(
        buffer,
        sizeof(buffer),
        "%lu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f",
        millis(),
        ax,
        ay,
        az,
        gx,
        gy,
        gz,
        temp.temperature
    );

    return String(buffer);
}