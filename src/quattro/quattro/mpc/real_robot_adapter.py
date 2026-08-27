#!/usr/bin/env python3
"""Adapter exposing the same data shape as the MuJoCo MpcRobot."""
from __future__ import annotations
import numpy as np

from .centroidal_mpc import LEG_KEYS


class RealRobotAdapter:
    def __init__(
        self,
        model,
        estimator,
        control_dt: float = 0.01,
        torque_limit: float = 2.0,
        nominal_q=None,
        gravity_update_every: int = 5,
    ):
        self.model = model
        self.estimator = estimator
        self.control_dt = float(control_dt)
        self.torque_limit = float(torque_limit)
        self.leg_slice = {k: slice(3*i, 3*i+3) for i, k in enumerate(LEG_KEYS)}
        self.nominal_q = np.asarray(
            nominal_q if nominal_q is not None else [0.0, 0.89867054, -1.53223802] * 4,
            dtype=float,
        ).reshape(12)

        # Nominal flat-ground geometry is independent of live state.
        feet_b = self.model.foot_positions_body(self.nominal_q)
        hips_b = self.model.hip_positions_body(self.nominal_q)
        com_b = self.model.com_body(self.nominal_q)
        nominal_body_z = -float(np.mean([p[2] for p in feet_b.values()]))
        self.nominal_com_height = nominal_body_z + float(com_b[2])
        self.nominal_foot_z = {k: 0.0 for k in LEG_KEYS}
        self.nominal_hip_to_foot_base = {k: feet_b[k] - hips_b[k] for k in LEG_KEYS}

        self._planned_contact = np.ones(4, dtype=bool)
        self._gravity_update_every = max(1, int(gravity_update_every))
        self._gravity_counter = 0
        self._gravity_cache = np.zeros(12)

    def set_planned_contact(self, contact):
        self._planned_contact = np.asarray(contact, dtype=bool).reshape(4).copy()

    def joint_positions(self):
        return self.estimator.q.copy()

    def joint_velocities(self):
        return self.estimator.qd.copy()

    def joint_bias_forces(self):
        if self._gravity_counter % self._gravity_update_every == 0:
            self._gravity_cache = self.model.gravity_bias_torques(
                self.estimator.q, self.estimator.R_world_body
            )
        self._gravity_counter += 1
        return self._gravity_cache.copy()

    def base_position(self):
        return self.estimator.body_position_world.copy()

    def base_rpy(self):
        return self.estimator.rpy.copy()

    def base_twist_world(self):
        return (
            self.estimator.body_velocity_world.copy(),
            self.estimator.omega_world.copy(),
        )

    def contacts(self):
        # No physical foot sensor in V1.  Planned contact is used deliberately.
        return self._planned_contact.astype(np.int32)

    def foot_positions_world(self):
        p0 = self.estimator.body_position_world
        R = self.estimator.R_world_body
        feet_b = self.model.foot_positions_body(self.estimator.q)
        return {k: p0 + R @ feet_b[k] for k in LEG_KEYS}

    def hip_positions_world(self):
        p0 = self.estimator.body_position_world
        R = self.estimator.R_world_body
        hips_b = self.model.hip_positions_body(self.estimator.q)
        return {k: p0 + R @ hips_b[k] for k in LEG_KEYS}

    def foot_jacobian_world(self, leg):
        Jb = self.model.foot_jacobian_body(leg, self.estimator.q)
        return self.estimator.R_world_body @ Jb

    def foot_velocity_world(self, leg):
        i = LEG_KEYS.index(leg)
        sl = slice(3*i, 3*i+3)
        p_b = self.model.foot_positions_body(self.estimator.q)[leg]
        r_w = self.estimator.R_world_body @ p_b
        Jw = self.foot_jacobian_world(leg)
        return (
            self.estimator.body_velocity_world
            + np.cross(self.estimator.omega_world, r_w)
            + Jw @ self.estimator.qd[sl]
        )

    def total_mass(self):
        return self.model.total_mass()

    def center_of_mass(self):
        return (
            self.estimator.body_position_world
            + self.estimator.R_world_body @ self.model.com_body(self.estimator.q)
        )

    def composite_inertia_world(self):
        Ib = self.model.composite_inertia_body(self.estimator.q)
        R = self.estimator.R_world_body
        return R @ Ib @ R.T
