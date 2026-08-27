#!/usr/bin/env python3
"""Real-robot Quattro PyMPC controller.

Inputs
------
/quattro/cmd     : high-level vx/vy/yaw command from quattro_sm
/quattro/imu     : BNO085 quaternion/gyro
/joint_states    : raw motor-coordinate feedback from SocketCAN or Teensy backend

Output
------
/quattro/joint_command : motor-coordinate MIT command fields
/quattro/gait_state    : planned stance/swing diagnostics

The high-level control law is kept close to quattro_pympc_port_v1:
- current whole-body COM/inertia from the URDF and measured q,
- centroidal MPC for stance GRFs,
- -J^T F stance torque (sign configurable),
- Raibert-style foothold,
- swing-only Bezier + Cartesian PD + J^T F.
"""
from __future__ import annotations

import math
import os
import time
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from ament_index_python.packages import get_package_share_directory
from sensor_msgs.msg import JointState

from quattro_msgs.msg import QuattroCmd, IMUdata, JointCommand, GaitState
from quattro.mpc.real_robot_model import RealRobotModel, MOTOR_NAMES
from quattro.mpc.state_estimator import BodyStateEstimator
from quattro.mpc.real_robot_adapter import RealRobotAdapter
from quattro.mpc.pympc_controller import PyMPCRealController, MpcCommand


class QuattroPyMPCCommander(Node):
    def __init__(self):
        super().__init__('quattro_pympc_commander')

        # Core rates / MPC
        self.declare_parameter('control_rate_hz', 100.0)
        self.declare_parameter('mpc_enabled', False)
        self.declare_parameter('horizon', 12)
        self.declare_parameter('mpc_dt', 0.02)
        self.declare_parameter('mpc_solve_every', 2)
        self.declare_parameter('step_freq', 1.4)
        self.declare_parameter('duty_factor', 0.65)
        self.declare_parameter('friction_mu', 0.6)
        self.declare_parameter('fz_max', 120.0)
        self.declare_parameter('torque_limit_nm', 2.0)
        self.declare_parameter('torque_slew_rate_nm_s', 80.0)
        self.declare_parameter('force_to_joint_sign', -1.0)
        self.declare_parameter('gravity_compensation', True)
        self.declare_parameter('gravity_update_every', 5)

        # Command conversion. QuattroCmd is historically normalized, not SI.
        self.declare_parameter('vx_scale_mps', 0.08)
        self.declare_parameter('vy_scale_mps', 0.06)
        self.declare_parameter('yaw_rate_scale_rad_s', 0.50)
        self.declare_parameter('swing_clearance_m', 0.035)

        # Estimator / freshness
        self.declare_parameter('imu_roll_offset_deg', -1.0)
        self.declare_parameter('imu_pitch_offset_deg', 5.8)
        self.declare_parameter('joint_stale_sec', 0.10)
        self.declare_parameter('imu_stale_sec', 0.10)

        # Actuator gains. In torque-mode PyMPC these default to zero because
        # posture/swing feedback is already inside the host torque controller.
        self.declare_parameter('mpc_actuator_kp', 0.0)
        self.declare_parameter('mpc_actuator_kd', 0.0)
        self.declare_parameter('disabled_hold_kp', 5.0)
        self.declare_parameter('disabled_hold_kd', 0.5)
        self.declare_parameter('pose_kp', 20.0)
        self.declare_parameter('pose_kd', 0.8)

        # Calibration semantics match the existing commander:
        # q_motor = direction * (q_model + offset)
        self.declare_parameter('calibration.direction', [1] * 12)
        self.declare_parameter('calibration.offset_deg', [0.0] * 12)
        self.declare_parameter('nominal_q_rad', [0.0, 0.89867054, -1.53223802] * 4)
        self.declare_parameter('urdf_path', '')

        self.control_rate = float(self.get_parameter('control_rate_hz').value)
        self.dt = 1.0 / max(self.control_rate, 1.0)
        self.vx_scale = float(self.get_parameter('vx_scale_mps').value)
        self.vy_scale = float(self.get_parameter('vy_scale_mps').value)
        self.yaw_scale = float(self.get_parameter('yaw_rate_scale_rad_s').value)
        self.clearance = float(self.get_parameter('swing_clearance_m').value)
        self.joint_stale = float(self.get_parameter('joint_stale_sec').value)
        self.imu_stale = float(self.get_parameter('imu_stale_sec').value)
        self.dir = np.asarray(self.get_parameter('calibration.direction').value, dtype=float).reshape(12)
        self.offset = np.radians(np.asarray(self.get_parameter('calibration.offset_deg').value, dtype=float).reshape(12))
        self.nominal_q = np.asarray(self.get_parameter('nominal_q_rad').value, dtype=float).reshape(12)

        urdf_path = str(self.get_parameter('urdf_path').value)
        if not urdf_path:
            urdf_path = os.path.join(
                get_package_share_directory('quattro_description'), 'urdf', 'quattro.urdf'
            )
        self.model = RealRobotModel(urdf_path)
        self.estimator = BodyStateEstimator(
            self.model,
            dt=self.dt,
            roll_offset_deg=float(self.get_parameter('imu_roll_offset_deg').value),
            pitch_offset_deg=float(self.get_parameter('imu_pitch_offset_deg').value),
        )
        self.robot = RealRobotAdapter(
            self.model,
            self.estimator,
            control_dt=self.dt,
            torque_limit=float(self.get_parameter('torque_limit_nm').value),
            nominal_q=self.nominal_q,
            gravity_update_every=int(self.get_parameter('gravity_update_every').value),
        )
        self.controller = PyMPCRealController(
            self.robot,
            horizon=int(self.get_parameter('horizon').value),
            mpc_dt=float(self.get_parameter('mpc_dt').value),
            step_freq=float(self.get_parameter('step_freq').value),
            duty_factor=float(self.get_parameter('duty_factor').value),
            mu=float(self.get_parameter('friction_mu').value),
            fz_max=float(self.get_parameter('fz_max').value),
            torque_limit=float(self.get_parameter('torque_limit_nm').value),
            torque_slew_rate=float(self.get_parameter('torque_slew_rate_nm_s').value),
            force_to_joint_sign=float(self.get_parameter('force_to_joint_sign').value),
            gravity_compensation=bool(self.get_parameter('gravity_compensation').value),
            mpc_solve_every=int(self.get_parameter('mpc_solve_every').value),
        )

        self.cmd = QuattroCmd()
        self.cmd.motion = 'Stop'
        self.cmd.movement = 'Stepping'
        self.cmd.pose_cmd = 'Normal'
        self.last_joint_rx = 0.0
        self.last_imu_rx = 0.0
        self._warn_time = 0.0
        self._was_enabled = False

        qos = QoSProfile(depth=1)
        self.create_subscription(QuattroCmd, '/quattro/cmd', self._cmd_cb, qos)
        self.create_subscription(IMUdata, '/quattro/imu', self._imu_cb, qos)
        self.create_subscription(JointState, '/joint_states', self._joint_cb, qos)
        self.joint_pub = self.create_publisher(JointCommand, '/quattro/joint_command', qos)
        self.gait_pub = self.create_publisher(GaitState, '/quattro/gait_state', qos)
        self.timer = self.create_timer(self.dt, self._tick)

        self.get_logger().info(
            f'PyMPC commander ready | mass={self.model.total_mass():.3f} kg | '
            f'nominal COM z={self.robot.nominal_com_height:.3f} m | enabled=False by default'
        )

    def _cmd_cb(self, msg):
        self.cmd = msg

    def _joint_cb(self, msg: JointState):
        if not msg.name or len(msg.position) != len(msg.name):
            return
        idx = {name: i for i, name in enumerate(msg.name)}
        if any(n not in idx for n in MOTOR_NAMES):
            return
        q_m = np.array([msg.position[idx[n]] for n in MOTOR_NAMES], dtype=float)
        qd_m = np.array([
            msg.velocity[idx[n]] if len(msg.velocity) > idx[n] else 0.0
            for n in MOTOR_NAMES
        ], dtype=float)
        # inverse calibration: q_model = dir*q_motor - offset
        q = self.dir * q_m - self.offset
        qd = self.dir * qd_m
        self.estimator.set_joint_state(q, qd)
        self.last_joint_rx = time.monotonic()

    def _imu_cb(self, msg: IMUdata):
        q = np.array([msg.quat_w, msg.quat_x, msg.quat_y, msg.quat_z], dtype=float)
        if np.linalg.norm(q) < 0.5:
            return
        gyro = np.radians(np.array([msg.gyro_x, msg.gyro_y, msg.gyro_z], dtype=float))
        self.estimator.set_imu(q, gyro)
        self.last_imu_rx = time.monotonic()

    def _fresh(self):
        now = time.monotonic()
        return (
            self.estimator.ready
            and (now - self.last_joint_rx) <= self.joint_stale
            and (now - self.last_imu_rx) <= self.imu_stale
        )

    def _model_to_motor_q(self, q_model):
        q_model = np.asarray(q_model, dtype=float).reshape(12)
        return self.dir * (q_model + self.offset)

    def _model_to_motor_qd(self, qd_model):
        return self.dir * np.asarray(qd_model, dtype=float).reshape(12)

    def _model_to_motor_tau(self, tau_model):
        return self.dir * np.asarray(tau_model, dtype=float).reshape(12)

    def _publish_joint_command(self, q_model, qd_model, tau_model, kp, kd):
        msg = JointCommand()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(MOTOR_NAMES)
        msg.position = self._model_to_motor_q(q_model).tolist()
        msg.velocity = self._model_to_motor_qd(qd_model).tolist()
        msg.kp = np.broadcast_to(np.asarray(kp, dtype=float), (12,)).astype(float).tolist()
        msg.kd = np.broadcast_to(np.asarray(kd, dtype=float), (12,)).astype(float).tolist()
        msg.torque_ff = self._model_to_motor_tau(tau_model).tolist()
        self.joint_pub.publish(msg)

    def _publish_motor_zero_pose(self):
        msg = JointCommand()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(MOTOR_NAMES)
        msg.position = [0.0] * 12
        msg.velocity = [0.0] * 12
        msg.kp = [float(self.get_parameter('pose_kp').value)] * 12
        msg.kd = [float(self.get_parameter('pose_kd').value)] * 12
        msg.torque_ff = [0.0] * 12
        self.joint_pub.publish(msg)

    def _publish_hold_current(self):
        if not self.estimator.have_joint:
            return
        self._publish_joint_command(
            self.estimator.q,
            np.zeros(12),
            np.zeros(12),
            float(self.get_parameter('disabled_hold_kp').value),
            float(self.get_parameter('disabled_hold_kd').value),
        )

    def _special_pose(self):
        pose = getattr(self.cmd, 'pose_cmd', 'Normal') or 'Normal'
        if pose == '0deg':
            self._publish_motor_zero_pose()
            return True
        if pose == 'Zero':
            q = np.zeros(12)
        elif pose == 'Sit':
            q = np.radians(np.array([0.0, 120.0, -135.0] * 4))
        else:
            return False
        self._publish_joint_command(
            q, np.zeros(12), np.zeros(12),
            float(self.get_parameter('pose_kp').value),
            float(self.get_parameter('pose_kd').value),
        )
        return True

    def _publish_gait_state(self, stand: bool):
        msg = GaitState()
        if stand:
            msg.stance = [True] * 4
            msg.phase = [0.0] * 4
            msg.gait = 'stand'
            msg.t_stance = 0.0
            msg.t_swing = 0.0
        else:
            msg.stance = [bool(v) for v in self.controller.last_planned_contact]
            msg.phase = [float(v) for v in self.controller.gait.leg_phase()]
            msg.gait = 'trot'
            msg.t_stance = float(self.controller.gait.stance_period)
            msg.t_swing = float(self.controller.gait.swing_period)
        self.gait_pub.publish(msg)

    def _tick(self):
        enabled = bool(self.get_parameter('mpc_enabled').value)
        if not enabled:
            if self._was_enabled:
                self.controller.last_tau[:] = 0.0
            self._was_enabled = False
            self._publish_hold_current()
            return
        self._was_enabled = True

        if not self._fresh():
            now = time.monotonic()
            if now - self._warn_time > 1.0:
                self.get_logger().warn('MPC waiting: joint/IMU feedback missing or stale')
                self._warn_time = now
            # Stop publishing. The low-level bridge watchdog will zero FF torque
            # and hold fresh measured joint positions.
            return

        if self._special_pose():
            return

        vx = float(self.cmd.x_velocity) * self.vx_scale
        vy = float(self.cmd.y_velocity) * self.vy_scale
        wz = float(self.cmd.rate) * self.yaw_scale
        moving = (
            self.cmd.motion == 'Go'
            and self.cmd.movement == 'Stepping'
            and (abs(vx) + abs(vy) + abs(wz)) > 1e-5
        )

        if moving:
            tau = self.controller.walk(MpcCommand(vx=vx, vy=vy, yaw_rate=wz, clearance=self.clearance))
            stand = False
        else:
            tau = self.controller.stand()
            stand = True

        # Controller already contains joint/body feedback. Keep the motor-side
        # MIT PD at zero by default so the real torque matches the simulation
        # architecture as closely as possible.
        self._publish_joint_command(
            self.estimator.q,
            np.zeros(12),
            tau,
            float(self.get_parameter('mpc_actuator_kp').value),
            float(self.get_parameter('mpc_actuator_kd').value),
        )
        self._publish_gait_state(stand)

        self.get_logger().info(
            f'{self.controller.last_mode} | rpy={np.round(self.estimator.rpy,3).tolist()} '
            f'v={np.round(self.estimator.body_velocity_world,3).tolist()} '
            f'Fz={np.round(self.controller.last_forces[:,2],1).tolist()} '
            f'tau_max={float(np.max(np.abs(tau))):.2f} '
            f'qp={self.controller.mpc.last_status}',
            throttle_duration_sec=1.0,
        )


def main(args=None):
    rclpy.init(args=args)
    node = QuattroPyMPCCommander()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
