#include "kalman_pid.h"
#include <math.h>

void kalman_init(Kalman2State *k, double q_pos, double q_vel, double r_meas) {
    k->x = 0.0;
    k->v = 0.0;
    k->P[0] = 0.5;
    k->P[1] = 0.0;
    k->P[2] = 0.0;
    k->P[3] = 0.5;
    k->q_pos = q_pos;
    k->q_vel = q_vel;
    k->r_meas = r_meas;
}

double kalman_step(Kalman2State *k, double meas, double dt) {
    double x_pred = k->x + k->v * dt;
    double v_pred = k->v;

    double p00 = k->P[0] + dt * (k->P[2] + k->P[1]) + dt * dt * k->P[3] + k->q_pos;
    double p01 = k->P[1] + dt * k->P[3];
    double p10 = k->P[2] + dt * k->P[3];
    double p11 = k->P[3] + k->q_vel;

    double y_innov = meas - x_pred;
    double s_cov = p00 + k->r_meas;
    double inv_s = 1.0 / s_cov;
    double k0 = p00 * inv_s;
    double k1 = p10 * inv_s;

    k->x = x_pred + k0 * y_innov;
    k->v = v_pred + k1 * y_innov;

    k->P[0] = (1.0 - k0) * p00;
    k->P[1] = (1.0 - k0) * p01;
    k->P[2] = p10 - k1 * p00;
    k->P[3] = p11 - k1 * p01;
    return k->x;
}

void pid_init(PidController *p, double kp, double ki, double kd, double max_out, double max_rate) {
    p->kp = kp;
    p->ki = ki;
    p->kd = kd;
    p->integral = 0.0;
    p->prev_err = 0.0;
    p->prev_out = 0.0;
    p->max_out = max_out;
    p->max_rate = max_rate;
}

double pid_step(PidController *p, double setpoint, double measured, double dt, int mode) {
    double err = setpoint - measured;
    double deriv = (err - p->prev_err) / dt;
    double raw = 0.0;

    switch (mode) {
        case 0:
            raw = p->kp * err;
            break;
        case 1:
            p->integral += err * dt;
            raw = p->kp * err + p->ki * p->integral;
            break;
        case 2:
            p->integral += err * dt;
            if (p->integral > 2.0) {
                p->integral = 2.0;
            } else if (p->integral < -2.0) {
                p->integral = -2.0;
            }
            raw = p->kp * err + p->ki * p->integral + p->kd * deriv;
            break;
        default:
            raw = 0.5 * p->kp * err + p->kd * deriv;
            break;
    }

    if (raw > p->max_out) {
        raw = p->max_out;
    } else if (raw < -p->max_out) {
        raw = -p->max_out;
    }

    double delta = raw - p->prev_out;
    double step_lim = p->max_rate * dt;
    int passes = 1;
    do {
        if (delta > step_lim) {
            raw = p->prev_out + step_lim;
        } else if (delta < -step_lim) {
            raw = p->prev_out - step_lim;
        }
        passes--;
    } while (passes > 0);

    p->prev_err = err;
    p->prev_out = raw;
    return raw;
}
