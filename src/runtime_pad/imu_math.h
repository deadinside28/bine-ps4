// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* The orientation maths for the controller's real sensors: quaternion integration, the tilt
 * correction from the accelerometer and the initial orientation. Pure functions (no SDL, no
 * state), so tests/test_pad.c can check them; the sensor reading is in motion.c. */
#ifndef BBPORT_IMU_MATH_H
#define BBPORT_IMU_MATH_H
#include <math.h>

/* x y z w, a rotation of the controller's frame into the world's. */
static inline void imu_quat_mul(const float a[4], const float b[4], float out[4]) {
    const float x=a[0]*b[3]+a[3]*b[0]+a[1]*b[2]-a[2]*b[1];
    const float y=a[1]*b[3]-a[0]*b[2]+a[3]*b[1]+a[2]*b[0];
    const float z=a[2]*b[3]+a[0]*b[1]-a[1]*b[0]+a[3]*b[2];
    const float w=a[3]*b[3]-a[0]*b[0]-a[1]*b[1]-a[2]*b[2];
    out[0]=x; out[1]=y; out[2]=z; out[3]=w;
}
static inline void imu_quat_normalize(float q[4]) {
    const float n=sqrtf(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]);
    if (n>1e-12f) for (int i=0;i<4;++i) q[i]/=n;
    else { q[0]=q[1]=q[2]=0.0f; q[3]=1.0f; }
}
/* The world's up (0, 1, 0) in the frame of the controller turned by q (q's inverse applied). */
static inline void imu_up_in_frame(const float q[4], float out[3]) {
    const float x=q[0], y=q[1], z=q[2], w=q[3];
    out[0]=2.0f*(x*y+w*z);
    out[1]=1.0f-2.0f*(x*x+z*z);
    out[2]=2.0f*(y*z-w*x);
}
/* One gyro step: q <- normalize(q + 0.5 dt q * (gyro, 0)). */
static inline void imu_quat_integrate(float q[4], const float gyro[3], float dt) {
    const float w[4]={gyro[0],gyro[1],gyro[2],0.0f};
    float dq[4];
    imu_quat_mul(q,w,dq);
    const float half=0.5f*dt;
    for (int i=0;i<4;++i) q[i]+=half*dq[i];
    imu_quat_normalize(q);
}
/* The rotation (body -> world) that brings the measured body-frame up to the world's up. */
static inline void imu_quat_from_up(const float up[3], float q[4]) {
    const float n=sqrtf(up[0]*up[0]+up[1]*up[1]+up[2]*up[2]);
    if (n<1e-6f) { q[0]=q[1]=q[2]=0.0f; q[3]=1.0f; return; }
    const float ux=up[0]/n, uy=up[1]/n, uz=up[2]/n;
    /* The shortest arc turning the body's up (ux uy uz) into the world's (0 1 0). */
    const float cx=-uz, cy=0.0f, cz=ux; /* cross(up, world-up) */
    const float s=sqrtf(cx*cx+cz*cz), c=uy;
    const float angle=atan2f(s,c);
    if (angle<1e-6f) { q[0]=q[1]=q[2]=0.0f; q[3]=1.0f; return; }
    if (s<1e-6f) { /* exactly upside down: any horizontal axis turns it over */ q[0]=1.0f; q[1]=q[2]=0.0f; q[3]=0.0f; return; }
    const float sn=sinf(angle*0.5f), axis[3]={cx/s,cy/s,cz/s};
    q[0]=axis[0]*sn; q[1]=axis[1]*sn; q[2]=axis[2]*sn; q[3]=cosf(angle*0.5f);
    imu_quat_normalize(q);
}
/* Turn q a little (alpha, 0..1 of the error) so that the world's up in the controller's frame
 * agrees with the accelerometer's gravity direction (body frame, any length). Yaw is left to the
 * gyro: only the smallest rotation is applied. Returns 0 when there is no usable direction. */
static inline int imu_tilt_correct(float q[4], const float accel[3], float alpha) {
    const float n=sqrtf(accel[0]*accel[0]+accel[1]*accel[1]+accel[2]*accel[2]);
    if (n<0.05f || alpha<=0.0f) return 0;
    const float a[3]={accel[0]/n,accel[1]/n,accel[2]/n};
    float u[3];
    imu_up_in_frame(q,u);
    /* cross(u, a) is the body-frame axis turning the predicted up to the measured one. */
    const float cx=u[1]*a[2]-u[2]*a[1];
    const float cy=u[2]*a[0]-u[0]*a[2];
    const float cz=u[0]*a[1]-u[1]*a[0];
    const float s=sqrtf(cx*cx+cy*cy+cz*cz);
    const float dot=u[0]*a[0]+u[1]*a[1]+u[2]*a[2];
    const float angle=atan2f(s,dot);
    if (angle<1e-6f) return 0;
    const float half=0.5f*angle*alpha;
    if (s<1e-6f) {
        /* Exactly upside down: any axis perpendicular to the predicted up turns it over. */
        float axis[3]={1.0f,0.0f,0.0f};
        if (fabsf(u[0])>0.9f) { axis[0]=0.0f; axis[1]=1.0f; }
        const float d=axis[0]*u[0]+axis[1]*u[1]+axis[2]*u[2];
        for (int i=0;i<3;++i) axis[i]-=d*u[i];
        float axis_sq=0.0f;
        for (int i=0;i<3;++i) axis_sq+=axis[i]*axis[i];
        const float an=sqrtf(axis_sq);
        if (an<1e-6f) return 0;
        const float sn=sinf(half)/an;
        const float cc[4]={-axis[0]*sn,-axis[1]*sn,-axis[2]*sn,cosf(half)};
        float out[4];
        imu_quat_mul(q,cc,out);
        for (int i=0;i<4;++i) q[i]=out[i];
        imu_quat_normalize(q);
        return 1;
    }
    const float sn=sinf(half)/s;
    /* c is the body-frame correction; q * conj(c) applies it after the current rotation. */
    const float cc[4]={-cx*sn,-cy*sn,-cz*sn,cosf(half)};
    float out[4];
    imu_quat_mul(q,cc,out);
    for (int i=0;i<4;++i) q[i]=out[i];
    imu_quat_normalize(q);
    return 1;
}
#endif
