#ifndef KALMAN_PID_H
#define KALMAN_PID_H

typedef struct {
    double x;
    double v;
    double P[4];
    double q_pos;
    double q_vel;
    double r_meas;
} Kalman2State;

typedef struct {
    double kp;
    double ki;
    double kd;
    double integral;
    double prev_err;
    double prev_out;
    double max_out;
    double max_rate;
} PidController;

void kalman_init(Kalman2State *k, double q_pos, double q_vel, double r_meas);
double kalman_step(Kalman2State *k, double meas, double dt);

void pid_init(PidController *p, double kp, double ki, double kd, double max_out, double max_rate);
double pid_step(PidController *p, double setpoint, double measured, double dt, int mode);

#endif
