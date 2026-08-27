#!/usr/bin/env python3
"""Blind flat-ground foothold planner used by the real-robot PyMPC controller."""
from __future__ import annotations
import numpy as np

from .centroidal_mpc import LEG_KEYS


def yaw_rotation(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class FootholdPlanner:
    def __init__(self, robot, velocity_gain: float = 0.10):
        self.robot = robot
        self.velocity_gain = float(velocity_gain)
        self.reset()

    def reset(self):
        feet = self.robot.foot_positions_world()
        self.lift_off = {k: feet[k].copy() for k in LEG_KEYS}
        self.touchdown = {k: feet[k].copy() for k in LEG_KEYS}

    def update_transitions(self, prev_contact, current_contact, ref_velocity_xy, stance_period):
        feet = self.robot.foot_positions_world()
        hips = self.robot.hip_positions_world()
        v_world, _ = self.robot.base_twist_world()
        yaw = float(self.robot.base_rpy()[2])
        Rwb_yaw = yaw_rotation(yaw)

        ref_xy = np.asarray(ref_velocity_xy, float).reshape(2)
        err_xy = v_world[:2] - ref_xy

        for i, leg in enumerate(LEG_KEYS):
            if bool(prev_contact[i]) and not bool(current_contact[i]):
                self.lift_off[leg] = feet[leg].copy()
                nominal = hips[leg] + Rwb_yaw @ self.robot.nominal_hip_to_foot_base[leg]
                td = nominal.copy()
                td[:2] += 0.5 * float(stance_period) * ref_xy
                td[:2] += self.velocity_gain * err_xy
                td[2] = self.robot.nominal_foot_z[leg]
                self.touchdown[leg] = td
            elif (not bool(prev_contact[i])) and bool(current_contact[i]):
                self.touchdown[leg] = feet[leg].copy()

        return self.lift_off, self.touchdown
