#!/usr/bin/env python3
"""Real-robot version of the validated quattro_pympc_port_v1 controller."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .centroidal_mpc import CentroidalMPC, LEG_KEYS
from .periodic_gait import PeriodicTrot
from .foothold_planner import FootholdPlanner
from .swing_trajectory import SwingTrajectory


@dataclass
class MpcCommand:
    vx: float = 0.0
    vy: float = 0.0
    yaw_rate: float = 0.0
    clearance: float = 0.035


class PyMPCRealController:
    def __init__(
        self,
        robot,
        horizon: int = 12,
        mpc_dt: float = 0.02,
        step_freq: float = 1.4,
        duty_factor: float = 0.65,
        mu: float = 0.6,
        fz_max: float = 120.0,
        torque_limit: float = 2.0,
        torque_slew_rate: float = 80.0,
        force_to_joint_sign: float = -1.0,
        gravity_compensation: bool = True,
        mpc_solve_every: int = 2,
        
    ):
        self.robot = robot
        self.mpc = CentroidalMPC(dt=mpc_dt, horizon=horizon, mu=mu, fz_max=fz_max)
        self.gait = PeriodicTrot(step_freq=step_freq, duty_factor=duty_factor)
        self.footholds = FootholdPlanner(robot)
        self.swing = SwingTrajectory(clearance=0.035)

        self.q_nom = self.robot.nominal_q.copy()
        self.yaw_ref = 0.0
        self.walk_started = False

        self.kp_swing = np.array([180.0, 180.0, 220.0])
        self.kd_swing = np.array([8.0, 8.0, 10.0])
        self.kd_stance_joint = 0.12
        

        self.torque_limit = float(min(torque_limit, robot.torque_limit))
        self.torque_slew_rate = float(torque_slew_rate)
        self.force_to_joint_sign = float(force_to_joint_sign)
        self.gravity_compensation = bool(gravity_compensation)
        self.mpc_solve_every = max(1, int(mpc_solve_every))
        self._mpc_counter = 0
        self.last_tau = np.zeros(12)

        self.last_forces = np.zeros((4, 3))
        self.last_planned_contact = np.ones(4, dtype=bool)
        self.last_schedule = np.ones((self.mpc.N, 4), dtype=bool)
        self.last_swing_progress = np.zeros(4)
        self.last_touchdown = {k: np.zeros(3) for k in LEG_KEYS}
        self.last_mode = "WAIT"

        self.kp_stand_posture = 0.0
        self.kd_stand_posture = 0.20
        self.last_tau_gravity = np.zeros(12)
        self.last_tau_jtf = np.zeros(12)
        self.last_tau_damping = np.zeros(12)
        self.last_tau_raw = np.zeros(12)

    def reset(self):
        self.gait.reset()
        self.footholds.reset()
        self.yaw_ref = float(self.robot.base_rpy()[2])
        self.walk_started = False
        self.last_tau[:] = 0.0
        self._mpc_counter = 0

    def _x0(self):
        com = self.robot.center_of_mass()
        rpy = self.robot.base_rpy()
        v, w = self.robot.base_twist_world()
        return np.r_[com, rpy, v, w]

    def _references(self, x0, cmd: MpcCommand):
        refs = np.zeros((self.mpc.N, 12))
        for k in range(self.mpc.N):
            t = (k + 1) * self.mpc.dt
            refs[k, 0] = x0[0] + cmd.vx * t
            refs[k, 1] = x0[1] + cmd.vy * t
            refs[k, 2] = self.robot.nominal_com_height
            refs[k, 3] = 0.0
            refs[k, 4] = 0.0
            refs[k, 5] = self.yaw_ref + cmd.yaw_rate * t
            refs[k, 6:9] = [cmd.vx, cmd.vy, 0.0]
            refs[k, 9:12] = [0.0, 0.0, cmd.yaw_rate]
        return refs

    def _solve_forces(self, schedule, cmd):
        x0 = self._x0()
        refs = self._references(x0, cmd)
        feet = self.robot.foot_positions_world()
        return self.mpc.solve(
            x0=x0,
            x_ref=refs,
            mass=self.robot.total_mass(),
            inertia_world=self.robot.composite_inertia_world(),
            foot_positions_world=feet,
            com_world=self.robot.center_of_mass(),
            contact_schedule=schedule,
        )

    def _slew_and_clip(self, tau):
        tau = np.clip(np.asarray(tau, float), -self.torque_limit, self.torque_limit)
        max_delta = self.torque_slew_rate * self.robot.control_dt
        tau = self.last_tau + np.clip(tau - self.last_tau, -max_delta, max_delta)
        tau = np.clip(tau, -self.torque_limit, self.torque_limit)
        self.last_tau = tau.copy()
        return tau

    def _bias(self):
        return self.robot.joint_bias_forces() if self.gravity_compensation else np.zeros(12)

    def stand(self):
        self.walk_started = False
        self.robot.set_planned_contact(np.ones(4, dtype=bool))
        self.robot.estimator.update(np.ones(4, dtype=bool))
        x0 = self._x0()

        # ===== DEBUG: static stand test =====
        # 실제 기본자세를 외부에서 유지하고 있다고 가정
        # estimator의 stance-foot 기반 velocity/height 추정을 임시로 제거한다.
        x0[2] = self.robot.nominal_com_height

        # linear velocity
        #x0[6:9] = 0.0

        # angular velocity
        #x0[9:12] = 0.0
        # ===================================

        self.yaw_ref = float(x0[5])
        ref = x0.copy()
        ref[2] = self.robot.nominal_com_height
        ref[3:5] = 0.0
        ref[6:12] = 0.0
        refs = np.repeat(ref[None, :], self.mpc.N, axis=0)
        schedule = np.ones((self.mpc.N, 4), dtype=bool)
        if self._mpc_counter % self.mpc_solve_every == 0 or self.last_mode != "STAND":
            forces = self.mpc.solve(
                x0, refs, self.robot.total_mass(), self.robot.composite_inertia_world(),
                self.robot.foot_positions_world(), self.robot.center_of_mass(), schedule,
            )
        else:
            forces = self.last_forces.copy()
        self._mpc_counter += 1

        #q = self.robot.joint_positions()
        #qd = self.robot.joint_velocities()
        #tau = self._bias()
        #for i, leg in enumerate(LEG_KEYS):
        #    sl = self.robot.leg_slice[leg]
        #    J = self.robot.foot_jacobian_world(leg)
        #    tau[sl] += self.force_to_joint_sign * (J.T @ forces[i])
        #    #tau[sl] += self.kp_stand_posture*(self.q_nom[sl]-q[sl]) - self.kd_stand_posture*qd[sl]
        #    tau[sl] += self.force_to_joint_sign * (J.T @ forces[i])
        #    tau[sl] += -self.kd_stand_posture * qd[sl]


        q = self.robot.joint_positions()
        qd = self.robot.joint_velocities()

        tau_gravity = self._bias()
        tau_jtf = np.zeros(12)
        tau_damping = np.zeros(12)

        for i, leg in enumerate(LEG_KEYS):
            sl = self.robot.leg_slice[leg]
            J = self.robot.foot_jacobian_world(leg)

            tau_jtf[sl] = self.force_to_joint_sign * (J.T @ forces[i])
            tau_damping[sl] = -self.kd_stand_posture * qd[sl]

        tau_raw = tau_gravity + tau_jtf + tau_damping

        # diagnostics
        self.last_tau_gravity = tau_gravity.copy()
        self.last_tau_jtf = tau_jtf.copy()
        self.last_tau_damping = tau_damping.copy()
        self.last_tau_raw = tau_raw.copy()

        tau = tau_raw

        self.last_forces = forces
        self.last_planned_contact[:] = True
        self.last_schedule = schedule
        self.last_swing_progress[:] = 0.0
        self.last_mode = "STAND"
        return self._slew_and_clip(tau)

    def walk(self, cmd: MpcCommand):
        if not self.walk_started:
            self.gait.reset()
            self.footholds.reset()
            self.yaw_ref = float(self.robot.base_rpy()[2])
            self.walk_started = True

        self.yaw_ref += cmd.yaw_rate * self.robot.control_dt
        self.swing.clearance = float(cmd.clearance)

        prev_contact = self.gait.current_contact.copy()
        planned_contact = self.gait.advance(self.robot.control_dt)
        self.robot.set_planned_contact(planned_contact)
        self.robot.estimator.update(planned_contact)
        phase_progress = self.gait.swing_progress()

        self.footholds.update_transitions(
            prev_contact=prev_contact,
            current_contact=planned_contact,
            ref_velocity_xy=np.array([cmd.vx, cmd.vy]),
            stance_period=self.gait.stance_period,
        )
        schedule = self.gait.contact_schedule(self.mpc.N, self.mpc.dt)
        contact_changed = not np.array_equal(planned_contact, self.last_planned_contact)
        if contact_changed or self._mpc_counter % self.mpc_solve_every == 0 or self.last_mode != "TROT":
            forces = self._solve_forces(schedule, cmd)
        else:
            forces = self.last_forces.copy()
        self._mpc_counter += 1

        qd = self.robot.joint_velocities()
        feet = self.robot.foot_positions_world()
        tau = self._bias()

        for i, leg in enumerate(LEG_KEYS):
            sl = self.robot.leg_slice[leg]
            J = self.robot.foot_jacobian_world(leg)
            if planned_contact[i]:
                tau[sl] += self.force_to_joint_sign * (J.T @ forces[i])
                tau[sl] += -self.kd_stance_joint * qd[sl]
            else:
                p_des, v_des = self.swing.sample(
                    self.footholds.lift_off[leg],
                    self.footholds.touchdown[leg],
                    phase_progress[i],
                    self.gait.swing_period,
                )
                p = feet[leg]
                v = self.robot.foot_velocity_world(leg)
                f_task = self.kp_swing*(p_des-p) + self.kd_swing*(v_des-v)
                tau[sl] += J.T @ f_task

        self.last_forces = forces
        self.last_planned_contact = planned_contact.copy()
        self.last_schedule = schedule.copy()
        self.last_swing_progress = phase_progress.copy()
        self.last_touchdown = {k: v.copy() for k, v in self.footholds.touchdown.items()}
        self.last_mode = "TROT"
        return self._slew_and_clip(tau)
