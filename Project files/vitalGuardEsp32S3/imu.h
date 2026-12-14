#ifndef IMU_H
#define IMU_H

struct ImuSample {
  float ax;
  float ay;
  float az;
  float gx;
  float gy;
  float gz;
};

void initIMU();
ImuSample readIMU();

#endif // IMU_H
