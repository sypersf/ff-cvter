#include <stdio.h>
#include <math.h>
#include "ahrs_madgwick.h"
#include "kalman_pid.h"

int main(void) {
    MadgwickAhrs ahrs;
    Kalman2State kalman;
    PidController pid;

    ahrs_init(&ahrs, 0.08);
    kalman_init(&kalman, 0.002, 0.01, 0.03);
    pid_init(&pid, 2.2, 0.8, 0.15, 1.5, 4.0);

    double dt = 0.01;
    for (int step = 0; step < 300; step++) {
        double t = (double)step * dt;
        double gx = 0.35 * sin(2.5 * t);
        double gy = -0.22 * cos(1.7 * t);
        double gz = 0.15 * sin(0.9 * t);
        double ax = 0.12 * sin(2.5 * t);
        double ay = -0.08 * cos(1.7 * t);
        double az = 1.0;

        ahrs_update_imu(&ahrs, gx, gy, gz, ax, ay, az, dt);
        double est_roll = kalman_step(&kalman, ahrs.roll, dt);
        double target = (step < 150) ? 0.15 : -0.1;
        int mode = step % 4;
        double u = pid_step(&pid, target, est_roll, dt, mode);
        printf("%.9g %.9g %.9g %.9g %.9g\n", ahrs.roll, ahrs.pitch, ahrs.yaw, est_roll, u);
    }
    return 0;
}
