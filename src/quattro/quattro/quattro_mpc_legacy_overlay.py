#!/usr/bin/env python3
"""Low-risk MPC overlay for the CURRENT real-robot stack.

Keep running the known-working path:
  quattro_commander -> /quattro/joints_cal -> mit_publisher_ros2_legacy

This node only adds:
  motor feedback + IMU + /quattro/gait_state -> centroidal MPC -> /quattro/torque_ff

Therefore the existing Bezier/IK swing and current SocketCAN MIT publisher are
left untouched. This is intended for the first supported standing/stance tests,
not as the final PyMPC architecture.
"""
from __future__ import annotations

import json
import math
import os
import time
import numpy as np

import rclpy
from rclpy.node import Node
from ament_index_python.packages import get_package_share_directory
from std_msgs.msg import String, Float32MultiArray

from quattro_msgs.msg import QuattroCmd, IMUdata, GaitState
from quattro.mpc.real_robot_model import RealRobotModel, LEG_KEYS
from quattro.mpc.state_estimator import BodyStateEstimator
from quattro.mpc.centroidal_mpc import CentroidalMPC
from quattro.mpc.legacy_gait_schedule import predict_contact_schedule


class LegacyMPCOverlay(Node):
    def __init__(self):
        super().__init__('quattro_mpc_legacy_overlay')
        self.declare_parameter('mpc_enabled', False)
        self.declare_parameter('control_rate_hz', 100.0)
        self.declare_parameter('mpc_dt', 0.02)
        self.declare_parameter('horizon', 12)
        self.declare_parameter('mpc_solve_every', 2)
        self.declare_parameter('friction_mu', 0.6)
        self.declare_parameter('fz_max', 120.0)
        self.declare_parameter('torque_limit_nm', 1.0)
        self.declare_parameter('torque_slew_rate_nm_s', 40.0)
        self.declare_parameter('force_to_joint_sign', -1.0)
        self.declare_parameter('stance_joint_damping', 0.08)
        self.declare_parameter('gravity_compensation', False)
        self.declare_parameter('vx_scale_mps', 0.08)
        self.declare_parameter('vy_scale_mps', 0.06)
        self.declare_parameter('yaw_rate_scale_rad_s', 0.5)
        self.declare_parameter('imu_roll_offset_deg', -1.0)
        self.declare_parameter('imu_pitch_offset_deg', 5.8)
        self.declare_parameter('feedback_stale_sec', 0.10)
        self.declare_parameter('imu_stale_sec', 0.10)
        self.declare_parameter('urdf_path', '')

        self.rate = float(self.get_parameter('control_rate_hz').value)
        self.dt = 1.0 / max(self.rate, 1.0)
        urdf = str(self.get_parameter('urdf_path').value)
        if not urdf:
            urdf = os.path.join(get_package_share_directory('quattro_description'), 'urdf', 'quattro.urdf')
        self.model = RealRobotModel(urdf)
        self.estimator = BodyStateEstimator(
            self.model,
            dt=self.dt,
            roll_offset_deg=float(self.get_parameter('imu_roll_offset_deg').value),
            pitch_offset_deg=float(self.get_parameter('imu_pitch_offset_deg').value),
        )
        self.mpc = CentroidalMPC(
            dt=float(self.get_parameter('mpc_dt').value),
            horizon=int(self.get_parameter('horizon').value),
            mu=float(self.get_parameter('friction_mu').value),
            fz_max=float(self.get_parameter('fz_max').value),
        )
        self.solve_every = max(1, int(self.get_parameter('mpc_solve_every').value))
        self.counter = 0
        self.last_forces = np.zeros((4,3))
        self.last_tau = np.zeros(12)
        self.yaw_ref = 0.0

        self.cmd = QuattroCmd(); self.cmd.motion='Stop'; self.cmd.movement='Stepping'
        self.stance = np.ones(4, dtype=bool)
        self.phase = np.zeros(4)
        self.t_stance = 0.0
        self.t_swing = 0.0
        self.last_fb = 0.0
        self.last_imu = 0.0
        self.last_gait = 0.0

        self.create_subscription(String, '/motor_feedback', self._fb_cb, 1)
        self.create_subscription(IMUdata, '/quattro/imu', self._imu_cb, 1)
        self.create_subscription(GaitState, '/quattro/gait_state', self._gait_cb, 1)
        self.create_subscription(QuattroCmd, '/quattro/cmd', self._cmd_cb, 1)
        self.pub = self.create_publisher(Float32MultiArray, '/quattro/torque_ff', 1)
        self.timer = self.create_timer(self.dt, self._tick)
        self.get_logger().info('Legacy MPC overlay ready; mpc_enabled=false by default')

    def _cmd_cb(self, msg):
        self.cmd = msg

    def _fb_cb(self, msg: String):
        try:
            fb = json.loads(msg.data)
            q = np.asarray(fb['joint_pos_rad'], dtype=float).reshape(12)
            qd = np.asarray(fb['joint_vel_radps'], dtype=float).reshape(12)
            stale = fb.get('stale_flags', [False]*12)
            if any(bool(v) for v in stale):
                return
            self.estimator.set_joint_state(q, qd)
            self.last_fb = time.monotonic()
        except Exception:
            return

    def _imu_cb(self, msg: IMUdata):
        q = np.array([msg.quat_w, msg.quat_x, msg.quat_y, msg.quat_z], dtype=float)
        if np.linalg.norm(q) < 0.5:
            return
        gyro = np.radians([msg.gyro_x, msg.gyro_y, msg.gyro_z])
        self.estimator.set_imu(q, gyro)
        self.last_imu = time.monotonic()

    def _gait_cb(self, msg: GaitState):
        self.stance = np.asarray(msg.stance, dtype=bool)
        self.phase = np.asarray(msg.phase, dtype=float)
        self.t_stance = float(msg.t_stance)
        self.t_swing = float(msg.t_swing)
        if msg.gait == 'stand':
            self.stance[:] = True
        self.last_gait = time.monotonic()

    def _publish_zero(self):
        m = Float32MultiArray(); m.data = [0.0]*12; self.pub.publish(m)

    def _x0(self):
        R = self.estimator.R_world_body
        com_b = self.model.com_body(self.estimator.q)
        com_w = self.estimator.body_position_world + R @ com_b
        return np.r_[com_w, self.estimator.rpy, self.estimator.body_velocity_world, self.estimator.omega_world]

    def _foot_world(self):
        p0, R = self.estimator.body_position_world, self.estimator.R_world_body
        return {k: p0 + R @ p for k,p in self.model.foot_positions_body(self.estimator.q).items()}

    def _refs(self, x0):
        vx = float(self.cmd.x_velocity) * float(self.get_parameter('vx_scale_mps').value)
        vy = float(self.cmd.y_velocity) * float(self.get_parameter('vy_scale_mps').value)
        wz = float(self.cmd.rate) * float(self.get_parameter('yaw_rate_scale_rad_s').value)
        if self.cmd.motion != 'Go':
            vx=vy=wz=0.0
        if self.counter == 0:
            self.yaw_ref = float(x0[5])
        self.yaw_ref += wz * self.dt
        # Nominal COM height from current level standing geometry.
        feet_nom = self.model.foot_positions_body(self.estimator.q)
        body_z = -float(np.mean([v[2] for v in feet_nom.values()]))
        z_ref = body_z + float(self.model.com_body(self.estimator.q)[2])
        refs = np.zeros((self.mpc.N,12))
        for k in range(self.mpc.N):
            t=(k+1)*self.mpc.dt
            refs[k,0]=x0[0]+vx*t; refs[k,1]=x0[1]+vy*t; refs[k,2]=z_ref
            refs[k,3:5]=0.0; refs[k,5]=self.yaw_ref+wz*t
            refs[k,6:9]=[vx,vy,0.0]; refs[k,9:12]=[0.0,0.0,wz]
        return refs

    def _tick(self):
        if not bool(self.get_parameter('mpc_enabled').value):
            self.last_tau[:] = 0.0
            self._publish_zero()
            return
        now=time.monotonic()
        stale=float(self.get_parameter('feedback_stale_sec').value)
        istale=float(self.get_parameter('imu_stale_sec').value)
        if (not self.estimator.ready or now-self.last_fb>stale or now-self.last_imu>istale):
            self._publish_zero(); return

        self.estimator.update(self.stance)
        x0=self._x0(); refs=self._refs(x0)
        schedule=predict_contact_schedule(
            self.stance, self.phase, self.t_stance, self.t_swing,
            self.mpc.N, self.mpc.dt,
        )
        if self.counter % self.solve_every == 0:
            R=self.estimator.R_world_body
            Ib=self.model.composite_inertia_body(self.estimator.q)
            Iw=R@Ib@R.T
            com=x0[:3]
            self.last_forces=self.mpc.solve(
                x0, refs, self.model.total_mass(), Iw, self._foot_world(), com, schedule
            )
        self.counter += 1

        tau=np.zeros(12)
        if bool(self.get_parameter('gravity_compensation').value):
            g=self.model.gravity_bias_torques(self.estimator.q, self.estimator.R_world_body)
        else:
            g=np.zeros(12)
        sign=float(self.get_parameter('force_to_joint_sign').value)
        damp=float(self.get_parameter('stance_joint_damping').value)
        R=self.estimator.R_world_body
        for i,leg in enumerate(LEG_KEYS):
            if not self.stance[i]:
                continue
            sl=slice(3*i,3*i+3)
            Jw=R@self.model.foot_jacobian_body(leg,self.estimator.q)
            tau[sl]=g[sl]+sign*(Jw.T@self.last_forces[i])-damp*self.estimator.qd[sl]

        lim=float(self.get_parameter('torque_limit_nm').value)
        slew=float(self.get_parameter('torque_slew_rate_nm_s').value)*self.dt
        tau=np.clip(tau,-lim,lim)
        tau=self.last_tau+np.clip(tau-self.last_tau,-slew,slew)
        tau=np.clip(tau,-lim,lim)
        self.last_tau=tau.copy()
        m=Float32MultiArray(); m.data=tau.tolist(); self.pub.publish(m)

        self.get_logger().info(
            f'overlay Fz={np.round(self.last_forces[:,2],1).tolist()} tau_max={np.max(np.abs(tau)):.2f} qp={self.mpc.last_status}',
            throttle_duration_sec=1.0,
        )


def main(args=None):
    rclpy.init(args=args)
    node=LegacyMPCOverlay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


if __name__ == '__main__':
    main()
