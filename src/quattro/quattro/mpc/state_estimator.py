#!/usr/bin/env python3
"""Minimal proprioceptive body-state estimator for the first Quattro MPC port.

The estimator uses:
- BNO085 orientation and angular velocity,
- joint q/qdot,
- planned stance feet,
- a flat-ground/no-slip assumption.

It deliberately does not pretend to be a production contact/terrain estimator.
For the first real-robot tests it provides the state quantities the centroidal
MPC needs without a foot contact sensor.
"""
from __future__ import annotations

import math
import numpy as np


def quat_wxyz_to_matrix(q):
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w*w + x*x + y*y + z*z)
    if n < 1e-9:
        return np.eye(3)
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ], dtype=float)


def matrix_to_rpy(R):
    R = np.asarray(R, dtype=float).reshape(3, 3)
    pitch = math.asin(float(np.clip(-R[2, 0], -1.0, 1.0)))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw], dtype=float)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]], dtype=float)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]], dtype=float)


class BodyStateEstimator:
    def __init__(
        self,
        model,
        dt: float = 0.01,
        roll_offset_deg: float = -1.0,
        pitch_offset_deg: float = 5.8,
        velocity_alpha: float = 0.35,
        height_alpha: float = 0.25,
        zero_initial_yaw: bool = True,
    ):
        self.model = model
        self.dt = float(dt)
        self.roll_offset = math.radians(float(roll_offset_deg))
        self.pitch_offset = math.radians(float(pitch_offset_deg))
        self.velocity_alpha = float(np.clip(velocity_alpha, 0.0, 1.0))
        self.height_alpha = float(np.clip(height_alpha, 0.0, 1.0))
        self.zero_initial_yaw = bool(zero_initial_yaw)

        self.q = np.zeros(12)
        self.qd = np.zeros(12)
        self.R_world_body = np.eye(3)
        self.rpy = np.zeros(3)
        self.omega_world = np.zeros(3)
        self.body_position_world = np.zeros(3)
        self.body_velocity_world = np.zeros(3)
        self.yaw0 = None
        self.have_joint = False
        self.have_imu = False
        self.initialized_height = False

    @property
    def ready(self) -> bool:
        return self.have_joint and self.have_imu

    def set_joint_state(self, q, qd):
        self.q = np.asarray(q, dtype=float).reshape(12).copy()
        self.qd = np.asarray(qd, dtype=float).reshape(12).copy()
        self.have_joint = True

    def set_imu(self, quat_wxyz, gyro_body_rad_s):
        R = quat_wxyz_to_matrix(quat_wxyz)
        # Match the existing real-robot IMU trim, but keep it parameterized.
        R = R @ rot_x(-self.roll_offset) @ rot_y(-self.pitch_offset)
        rpy_abs = matrix_to_rpy(R)
        if self.zero_initial_yaw and self.yaw0 is None:
            self.yaw0 = float(rpy_abs[2])
        if self.zero_initial_yaw and self.yaw0 is not None:
            cy, sy = math.cos(-self.yaw0), math.sin(-self.yaw0)
            Rz0 = np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]], dtype=float)
            R = Rz0 @ R
        self.R_world_body = R
        self.rpy = matrix_to_rpy(R)
        gyro_body = np.asarray(gyro_body_rad_s, dtype=float).reshape(3)
        self.omega_world = R @ gyro_body
        self.have_imu = True

    def update(self, stance_mask):
        if not self.ready:
            return
        stance = np.asarray(stance_mask, dtype=bool).reshape(4)
        feet_b = self.model.foot_positions_body(self.q)
        vel_candidates = []
        height_candidates = []
        legs = ("FL", "FR", "BL", "BR")

        for i, leg in enumerate(legs):
            if not stance[i]:
                continue
            p_b = feet_b[leg]
            p_rel_w = self.R_world_body @ p_b
            J_b = self.model.foot_jacobian_body(leg, self.q)
            sl = slice(3*i, 3*i+3)
            v_joint_w = self.R_world_body @ (J_b @ self.qd[sl])
            # v_foot ~= 0 = v_body + omega x r + R J qdot
            v_body = -np.cross(self.omega_world, p_rel_w) - v_joint_w
            vel_candidates.append(v_body)
            # Flat-ground assumption: p_foot_world.z = 0
            height_candidates.append(-float(p_rel_w[2]))

        if vel_candidates:
            v_meas = np.mean(np.vstack(vel_candidates), axis=0)
            a = self.velocity_alpha
            self.body_velocity_world = (1.0-a)*self.body_velocity_world + a*v_meas

        self.body_position_world[:2] += self.body_velocity_world[:2] * self.dt

        if height_candidates:
            z_meas = float(np.median(height_candidates))
            if not self.initialized_height:
                self.body_position_world[2] = z_meas
                self.initialized_height = True
            else:
                a = self.height_alpha
                self.body_position_world[2] = (1.0-a)*self.body_position_world[2] + a*z_meas
        else:
            self.body_position_world[2] += self.body_velocity_world[2] * self.dt
