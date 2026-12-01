#ifndef AHRS_MADGWICK_H
#define AHRS_MADGWICK_H

typedef struct {
    double q0;
    double q1;
    double q2;
    double q3;
    double beta;
    double roll;
    double pitch;
    double yaw;
} MadgwickAhrs;

void ahrs_init(MadgwickAhrs *s, double beta);
void ahrs_update_imu(MadgwickAhrs *s, double gx, double gy, double gz,
                     double ax, double ay, double az, double dt);

#endif
