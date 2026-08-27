#!/usr/bin/env python3
"""Swing-only cubic Bezier foot trajectory.

Unlike the old Quattro gait, there is deliberately NO stance penetration curve.
Stance feet are handled by MPC GRFs only.
"""
from __future__ import annotations
import numpy as np


def _bezier3(p0, p1, p2, p3, s):
    s = float(np.clip(s, 0.0, 1.0))
    a = 1.0 - s
    p = a**3*p0 + 3*a*a*s*p1 + 3*a*s*s*p2 + s**3*p3
    dp_ds = 3*a*a*(p1-p0) + 6*a*s*(p2-p1) + 3*s*s*(p3-p2)
    return p, dp_ds


class SwingTrajectory:
    def __init__(self, clearance: float = 0.035):
        self.clearance = float(clearance)

    def sample(self, lift_off: np.ndarray, touchdown: np.ndarray, progress: float, swing_period: float):
        lift_off = np.asarray(lift_off, float).reshape(3)
        touchdown = np.asarray(touchdown, float).reshape(3)
        s = float(np.clip(progress, 0.0, 1.0))

        # Two cubic segments: lift -> apex and apex -> touchdown.  Endpoint
        # control points are duplicated so vertical velocity tends to zero at
        # lift-off, apex, and touchdown.
        mid_xy = 0.5 * (lift_off[:2] + touchdown[:2])
        apex_z = max(lift_off[2], touchdown[2]) + self.clearance
        apex = np.array([mid_xy[0], mid_xy[1], apex_z])

        if s <= 0.5:
            u = 2.0 * s
            p0 = lift_off
            p1 = lift_off
            p2 = np.array([lift_off[0], lift_off[1], apex_z])
            p3 = apex
            p, dp_du = _bezier3(p0, p1, p2, p3, u)
        else:
            u = 2.0 * (s - 0.5)
            p0 = apex
            p1 = np.array([touchdown[0], touchdown[1], apex_z])
            p2 = touchdown
            p3 = touchdown
            p, dp_du = _bezier3(p0, p1, p2, p3, u)

        # u changes from 0->1 over half the swing period.
        du_dt = 2.0 / max(float(swing_period), 1e-6)
        v = dp_du * du_dt
        return p, v
