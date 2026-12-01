#include "ahrs_madgwick.h"
#include <math.h>

void ahrs_init(MadgwickAhrs *s, double beta) {
    s->q0 = 1.0;
    s->q1 = 0.0;
    s->q2 = 0.0;
    s->q3 = 0.0;
    s->beta = beta;
    s->roll = 0.0;
    s->pitch = 0.0;
    s->yaw = 0.0;
}

void ahrs_update_imu(MadgwickAhrs *s, double gx, double gy, double gz,
                     double ax, double ay, double az, double dt) {
    double q0 = s->q0;
    double q1 = s->q1;
    double q2 = s->q2;
    double q3 = s->q3;

    double qDot1 = 0.5 * (-q1 * gx - q2 * gy - q3 * gz);
    double qDot2 = 0.5 * (q0 * gx + q2 * gz - q3 * gy);
    double qDot3 = 0.5 * (q0 * gy - q1 * gz + q3 * gx);
    double qDot4 = 0.5 * (q0 * gz + q1 * gy - q2 * gx);

    double a_norm = sqrt(ax * ax + ay * ay + az * az);
    if (a_norm > 1e-6) {
        double recip_norm = 1.0 / a_norm;
        ax *= recip_norm;
        ay *= recip_norm;
        az *= recip_norm;

        double _2q0 = 2.0 * q0;
        double _2q1 = 2.0 * q1;
        double _2q2 = 2.0 * q2;
        double _2q3 = 2.0 * q3;
        double _4q0 = 4.0 * q0;
        double _4q1 = 4.0 * q1;
        double _4q2 = 4.0 * q2;
        double _8q1 = 8.0 * q1;
        double _8q2 = 8.0 * q2;
        double q0q0 = q0 * q0;
        double q1q1 = q1 * q1;
        double q2q2 = q2 * q2;
        double q3q3 = q3 * q3;

        double f0 = 2.0 * (q1 * q3 - q0 * q2) - ax;
        double f1 = 2.0 * (q0 * q1 + q2 * q3) - ay;
        double f2 = 2.0 * (0.5 - q1q1 - q2q2) - az;

        double s0 = _4q0 * q2q2 + _2q2 * ax + _4q0 * q1q1 - _2q1 * ay;
        double s1 = _4q1 * q3q3 - _2q3 * ax + 4.0 * q0q0 * q1 - _2q0 * ay - _4q1 + _8q1 * q1q1 + _8q1 * q2q2 + _4q1 * az;
        double s2 = 4.0 * q0q0 * q2 + _2q0 * ax + _4q2 * q3q3 - _2q3 * ay - _4q2 + _8q2 * q1q1 + _8q2 * q2q2 + _4q2 * az;
        double s3 = 4.0 * q1q1 * q3 - _2q1 * ax + 4.0 * q2q2 * q3 - _2q2 * ay;

        (void)f0;
        (void)f1;
        (void)f2;

        double g_norm = sqrt(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3);
        if (g_norm > 1e-8) {
            double recip_s = 1.0 / g_norm;
            s0 *= recip_s;
            s1 *= recip_s;
            s2 *= recip_s;
            s3 *= recip_s;

            qDot1 -= s->beta * s0;
            qDot2 -= s->beta * s1;
            qDot3 -= s->beta * s2;
            qDot4 -= s->beta * s3;
        }
    }

    q0 += qDot1 * dt;
    q1 += qDot2 * dt;
    q2 += qDot3 * dt;
    q3 += qDot4 * dt;

    double q_norm = sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
    if (q_norm > 1e-8) {
        double inv_q = 1.0 / q_norm;
        q0 *= inv_q;
        q1 *= inv_q;
        q2 *= inv_q;
        q3 *= inv_q;
    }

    s->q0 = q0;
    s->q1 = q1;
    s->q2 = q2;
    s->q3 = q3;

    double sinr_cosp = 2.0 * (q0 * q1 + q2 * q3);
    double cosr_cosp = 1.0 - 2.0 * (q1 * q1 + q2 * q2);
    s->roll = atan2(sinr_cosp, cosr_cosp);

    double sinp = 2.0 * (q0 * q2 - q3 * q1);
    if (sinp > 0.999) {
        sinp = 0.999;
    } else if (sinp < -0.999) {
        sinp = -0.999;
    }
    s->pitch = asin(sinp);

    double siny_cosp = 2.0 * (q0 * q3 + q1 * q2);
    double cosy_cosp = 1.0 - 2.0 * (q2 * q2 + q3 * q3);
    s->yaw = atan2(siny_cosp, cosy_cosp);
}
