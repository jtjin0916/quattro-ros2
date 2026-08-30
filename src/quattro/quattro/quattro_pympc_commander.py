#!/usr/bin/env python3
"""Real-robot Quattro PyMPC controller.

Threaded architecture
---------------------
ROS / actuator loop:
    100 Hz

Controller worker:
    50 Hz

Centroidal MPC solve:
    controller_worker_rate_hz / mpc_solve_every
    default = 50 / 2 = 25 Hz

The heavy PyMPC controller is NOT executed inside the ROS timer callback.
The ROS timer only publishes the latest torque calculated by the worker.
"""

from __future__ import annotations

import math
import os
import time
import threading

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from ament_index_python.packages import get_package_share_directory
from sensor_msgs.msg import JointState

from quattro_msgs.msg import (
    QuattroCmd,
    IMUdata,
    JointCommand,
    GaitState,
)

from quattro.mpc.real_robot_model import (
    RealRobotModel,
    MOTOR_NAMES,
)
from quattro.mpc.state_estimator import BodyStateEstimator
from quattro.mpc.real_robot_adapter import RealRobotAdapter
from quattro.mpc.pympc_controller import (
    PyMPCRealController,
    MpcCommand,
)


class QuattroPyMPCCommander(Node):

    def __init__(self):
        super().__init__('quattro_pympc_commander')

        # ==============================================================
        # Parameters
        # ==============================================================

        # Fast ROS / actuator loop
        self.declare_parameter('control_rate_hz', 100.0)

        # Heavy controller worker
        self.declare_parameter('controller_worker_rate_hz', 50.0)

        self.declare_parameter('mpc_enabled', False)

        self.declare_parameter('horizon', 12)
        self.declare_parameter('mpc_dt', 0.02)

        # worker 50 Hz / solve_every 2 = MPC 25 Hz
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

        # Command scaling
        self.declare_parameter('vx_scale_mps', 0.08)
        self.declare_parameter('vy_scale_mps', 0.06)
        self.declare_parameter('yaw_rate_scale_rad_s', 0.50)

        self.declare_parameter(
            'swing_clearance_m',
            0.035,
        )

        # Feedback freshness
        self.declare_parameter('joint_stale_sec', 0.10)
        self.declare_parameter('imu_stale_sec', 0.10)

        # If worker stops updating torque for too long,
        # abandon the old MPC torque and hold current pose.
        self.declare_parameter(
            'mpc_output_stale_sec',
            0.20,
        )

        # IMU calibration
        self.declare_parameter(
            'imu_roll_offset_deg',
            -1.0,
        )
        self.declare_parameter(
            'imu_pitch_offset_deg',
            5.8,
        )

        # Motor-side MIT PD
        self.declare_parameter(
            'mpc_actuator_kp',
            20.0,
        )
        self.declare_parameter(
            'mpc_actuator_kd',
            1.5,
        )

        self.declare_parameter(
            'disabled_hold_kp',
            5.0,
        )
        self.declare_parameter(
            'disabled_hold_kd',
            0.5,
        )

        self.declare_parameter(
            'pose_kp',
            3.0,
        )
        self.declare_parameter(
            'pose_kd',
            0.5,
        )

        # Debug
        self.declare_parameter(
            'debug_log_hz',
            0.0,
        )

        # Calibration
        self.declare_parameter(
            'calibration.direction',
            [1] * 12,
        )

        self.declare_parameter(
            'calibration.offset_deg',
            [0.0] * 12,
        )

        self.declare_parameter(
            'nominal_q_rad',
            [0.0, 0.89867054, -1.53223802] * 4,
        )

        self.declare_parameter(
            'urdf_path',
            '',
        )

        # ==============================================================
        # Rates
        # ==============================================================

        self.control_rate = float(
            self.get_parameter(
                'control_rate_hz'
            ).value
        )

        self.control_dt = (
            1.0 / max(self.control_rate, 1.0)
        )

        self.worker_rate = float(
            self.get_parameter(
                'controller_worker_rate_hz'
            ).value
        )

        self.worker_dt = (
            1.0 / max(self.worker_rate, 1.0)
        )

        self.mpc_solve_every = int(
            self.get_parameter(
                'mpc_solve_every'
            ).value
        )

        self.mpc_output_stale = float(
            self.get_parameter(
                'mpc_output_stale_sec'
            ).value
        )

        # ==============================================================
        # Command scaling
        # ==============================================================

        self.vx_scale = float(
            self.get_parameter(
                'vx_scale_mps'
            ).value
        )

        self.vy_scale = float(
            self.get_parameter(
                'vy_scale_mps'
            ).value
        )

        self.yaw_scale = float(
            self.get_parameter(
                'yaw_rate_scale_rad_s'
            ).value
        )

        self.clearance = float(
            self.get_parameter(
                'swing_clearance_m'
            ).value
        )

        # ==============================================================
        # Freshness
        # ==============================================================

        self.joint_stale = float(
            self.get_parameter(
                'joint_stale_sec'
            ).value
        )

        self.imu_stale = float(
            self.get_parameter(
                'imu_stale_sec'
            ).value
        )

        # ==============================================================
        # Calibration
        # ==============================================================

        self.dir = np.asarray(
            self.get_parameter(
                'calibration.direction'
            ).value,
            dtype=float,
        ).reshape(12)

        self.offset = np.radians(
            np.asarray(
                self.get_parameter(
                    'calibration.offset_deg'
                ).value,
                dtype=float,
            ).reshape(12)
        )

        self.nominal_q = np.asarray(
            self.get_parameter(
                'nominal_q_rad'
            ).value,
            dtype=float,
        ).reshape(12)

        # ==============================================================
        # Robot model
        #
        # IMPORTANT:
        # model / estimator / robot / controller are used ONLY
        # by the controller worker.
        #
        # ROS callbacks only update simple numpy buffers.
        # ==============================================================

        urdf_path = str(
            self.get_parameter(
                'urdf_path'
            ).value
        )

        if not urdf_path:
            urdf_path = os.path.join(
                get_package_share_directory(
                    'quattro_description'
                ),
                'urdf',
                'quattro.urdf',
            )

        self.model = RealRobotModel(
            urdf_path
        )

        # Controller worker runs at worker_rate,
        # therefore estimator dt also follows worker_dt.
        self.estimator = BodyStateEstimator(
            self.model,
            dt=self.worker_dt,
            roll_offset_deg=float(
                self.get_parameter(
                    'imu_roll_offset_deg'
                ).value
            ),
            pitch_offset_deg=float(
                self.get_parameter(
                    'imu_pitch_offset_deg'
                ).value
            ),
        )

        self.robot = RealRobotAdapter(
            self.model,
            self.estimator,
            control_dt=self.worker_dt,
            torque_limit=float(
                self.get_parameter(
                    'torque_limit_nm'
                ).value
            ),
            nominal_q=self.nominal_q,
            gravity_update_every=int(
                self.get_parameter(
                    'gravity_update_every'
                ).value
            ),
        )

        self.controller = PyMPCRealController(
            self.robot,
            horizon=int(
                self.get_parameter(
                    'horizon'
                ).value
            ),
            mpc_dt=float(
                self.get_parameter(
                    'mpc_dt'
                ).value
            ),
            step_freq=float(
                self.get_parameter(
                    'step_freq'
                ).value
            ),
            duty_factor=float(
                self.get_parameter(
                    'duty_factor'
                ).value
            ),
            mu=float(
                self.get_parameter(
                    'friction_mu'
                ).value
            ),
            fz_max=float(
                self.get_parameter(
                    'fz_max'
                ).value
            ),
            torque_limit=float(
                self.get_parameter(
                    'torque_limit_nm'
                ).value
            ),
            torque_slew_rate=float(
                self.get_parameter(
                    'torque_slew_rate_nm_s'
                ).value
            ),
            force_to_joint_sign=float(
                self.get_parameter(
                    'force_to_joint_sign'
                ).value
            ),
            gravity_compensation=bool(
                self.get_parameter(
                    'gravity_compensation'
                ).value
            ),
            mpc_solve_every=self.mpc_solve_every,
        )

        # ==============================================================
        # Shared sensor buffers
        #
        # ROS callbacks write here.
        # MPC worker copies from here.
        # ==============================================================

        self._state_lock = threading.Lock()

        self._latest_q = np.zeros(
            12,
            dtype=float,
        )

        self._latest_qd = np.zeros(
            12,
            dtype=float,
        )

        self._latest_imu_q = np.array(
            [1.0, 0.0, 0.0, 0.0],
            dtype=float,
        )

        self._latest_gyro = np.zeros(
            3,
            dtype=float,
        )

        self._have_joint = False
        self._have_imu = False

        self.last_joint_rx = 0.0
        self.last_imu_rx = 0.0

        self.last_joint_age = math.inf
        self.last_imu_age = math.inf

        # ==============================================================
        # Shared command buffer
        # ==============================================================

        self._cmd_lock = threading.Lock()

        self._cmd_motion = 'Stop'
        self._cmd_movement = 'Stepping'
        self._cmd_pose = 'Normal'

        self._cmd_x = 0.0
        self._cmd_y = 0.0
        self._cmd_rate = 0.0

        # ==============================================================
        # Worker output buffer
        # ==============================================================

        self._output_lock = threading.Lock()

        self._latest_tau = np.zeros(
            12,
            dtype=float,
        )

        self._tau_valid = False

        self._latest_tau_time = 0.0

        self._latest_diag = None

        self._worker_error = None

        # Set from the 100 Hz ROS loop.
        # Worker only reads this boolean.
        self._mpc_enabled_cache = False

        # ==============================================================
        # State
        # ==============================================================

        self._was_enabled = False

        self._warn_time = 0.0
        self._output_warn_time = 0.0
        self._last_debug_log = 0.0

        # ==============================================================
        # ROS interfaces
        # ==============================================================

        qos = QoSProfile(
            depth=1
        )

        self.create_subscription(
            QuattroCmd,
            '/quattro/cmd',
            self._cmd_cb,
            qos,
        )

        self.create_subscription(
            IMUdata,
            '/quattro/imu',
            self._imu_cb,
            qos,
        )

        self.create_subscription(
            JointState,
            '/joint_states',
            self._joint_cb,
            qos,
        )

        self.joint_pub = self.create_publisher(
            JointCommand,
            '/quattro/joint_command',
            qos,
        )

        self.gait_pub = self.create_publisher(
            GaitState,
            '/quattro/gait_state',
            qos,
        )

        # FAST 100 Hz ROS / actuator loop
        self.timer = self.create_timer(
            self.control_dt,
            self._tick,
        )

        # ==============================================================
        # MPC worker
        # ==============================================================

        self._stop_event = threading.Event()

        self._worker_thread = threading.Thread(
            target=self._controller_worker_loop,
            name='quattro_mpc_worker',
            daemon=True,
        )

        self._worker_thread.start()

        estimated_mpc_rate = (
            self.worker_rate
            / max(self.mpc_solve_every, 1)
        )

        self.get_logger().info(
            f'PyMPC commander ready | '
            f'mass={self.model.total_mass():.3f} kg | '
            f'nominal COM z={self.robot.nominal_com_height:.3f} m | '
            f'actuator={self.control_rate:.1f} Hz | '
            f'worker={self.worker_rate:.1f} Hz | '
            f'MPC solve≈{estimated_mpc_rate:.1f} Hz | '
            f'enabled=False'
        )

    # ==================================================================
    # ROS callbacks
    # ==================================================================

    def _cmd_cb(self, msg: QuattroCmd):

        with self._cmd_lock:

            self._cmd_motion = (
                msg.motion or 'Stop'
            )

            self._cmd_movement = (
                msg.movement or 'Stepping'
            )

            self._cmd_pose = (
                msg.pose_cmd or 'Normal'
            )

            self._cmd_x = float(
                msg.x_velocity
            )

            self._cmd_y = float(
                msg.y_velocity
            )

            self._cmd_rate = float(
                msg.rate
            )

    def _joint_cb(
        self,
        msg: JointState,
    ):

        if (
            not msg.name
            or len(msg.position)
            != len(msg.name)
        ):
            return

        idx = {
            name: i
            for i, name
            in enumerate(msg.name)
        }

        if any(
            n not in idx
            for n in MOTOR_NAMES
        ):
            return

        q_m = np.array(
            [
                msg.position[idx[n]]
                for n in MOTOR_NAMES
            ],
            dtype=float,
        )

        qd_m = np.array(
            [
                (
                    msg.velocity[idx[n]]
                    if len(msg.velocity) > idx[n]
                    else 0.0
                )
                for n in MOTOR_NAMES
            ],
            dtype=float,
        )

        # inverse calibration
        #
        # q_model =
        # direction*q_motor - offset

        q = (
            self.dir * q_m
            - self.offset
        )

        qd = (
            self.dir * qd_m
        )

        now = time.monotonic()

        # Only a tiny buffer copy happens
        # inside the ROS callback.
        with self._state_lock:

            self._latest_q[:] = q
            self._latest_qd[:] = qd

            self._have_joint = True

            self.last_joint_rx = now

    def _imu_cb(
        self,
        msg: IMUdata,
    ):

        q = np.array(
            [
                msg.quat_w,
                msg.quat_x,
                msg.quat_y,
                msg.quat_z,
            ],
            dtype=float,
        )

        if np.linalg.norm(q) < 0.5:
            return

        gyro = np.radians(
            np.array(
                [
                    msg.gyro_x,
                    msg.gyro_y,
                    msg.gyro_z,
                ],
                dtype=float,
            )
        )

        now = time.monotonic()

        with self._state_lock:

            self._latest_imu_q[:] = q
            self._latest_gyro[:] = gyro

            self._have_imu = True

            self.last_imu_rx = now

    # ==================================================================
    # Buffer helpers
    # ==================================================================

    def _get_state_snapshot(self):

        now = time.monotonic()

        with self._state_lock:

            q = self._latest_q.copy()
            qd = self._latest_qd.copy()

            imu_q = (
                self._latest_imu_q.copy()
            )

            gyro = (
                self._latest_gyro.copy()
            )

            have_joint = self._have_joint
            have_imu = self._have_imu

            joint_rx = self.last_joint_rx
            imu_rx = self.last_imu_rx

        joint_age = (
            now - joint_rx
            if have_joint
            else math.inf
        )

        imu_age = (
            now - imu_rx
            if have_imu
            else math.inf
        )

        fresh = (
            have_joint
            and have_imu
            and joint_age <= self.joint_stale
            and imu_age <= self.imu_stale
        )

        return {
            'q': q,
            'qd': qd,
            'imu_q': imu_q,
            'gyro': gyro,
            'joint_age': joint_age,
            'imu_age': imu_age,
            'fresh': fresh,
            'have_joint': have_joint,
            'have_imu': have_imu,
        }

    def _get_cmd_snapshot(self):

        with self._cmd_lock:

            return {
                'motion': self._cmd_motion,
                'movement': self._cmd_movement,
                'pose': self._cmd_pose,
                'x': self._cmd_x,
                'y': self._cmd_y,
                'rate': self._cmd_rate,
            }

    def _fresh(self):

        state = self._get_state_snapshot()

        self.last_joint_age = (
            state['joint_age']
        )

        self.last_imu_age = (
            state['imu_age']
        )

        return state['fresh']

    def _invalidate_tau(self):

        with self._output_lock:

            self._latest_tau[:] = 0.0

            self._tau_valid = False

    # ==================================================================
    # MPC worker
    # ==================================================================

    def _controller_worker_loop(self):

        period = self.worker_dt

        next_run = time.monotonic()

        was_enabled = False

        while not self._stop_event.is_set():

            now = time.monotonic()

            wait_time = (
                next_run - now
            )

            if wait_time > 0.0:

                self._stop_event.wait(
                    wait_time
                )

                continue

            # Prevent endless catch-up if one QP
            # solve took much longer than expected.
            if (
                now - next_run
                > 3.0 * period
            ):
                next_run = now

            next_run += period

            # ----------------------------------------------------------
            # MPC disabled
            # ----------------------------------------------------------

            if not self._mpc_enabled_cache:

                if was_enabled:

                    self.controller.last_tau[:] = (
                        0.0
                    )

                    self._invalidate_tau()

                was_enabled = False

                continue

            was_enabled = True

            # ----------------------------------------------------------
            # Get latest sensor snapshot
            # ----------------------------------------------------------

            state = (
                self._get_state_snapshot()
            )

            if not state['fresh']:

                self._invalidate_tau()

                continue

            # ----------------------------------------------------------
            # Get latest command
            # ----------------------------------------------------------

            cmd = (
                self._get_cmd_snapshot()
            )

            # Special poses are handled by
            # the fast ROS loop.
            if cmd['pose'] != 'Normal':

                self._invalidate_tau()

                continue

            # ----------------------------------------------------------
            # Feed snapshot into worker-owned estimator
            # ----------------------------------------------------------

            try:

                self.estimator.set_joint_state(
                    state['q'],
                    state['qd'],
                )

                self.estimator.set_imu(
                    state['imu_q'],
                    state['gyro'],
                )

                if not self.estimator.ready:

                    self._invalidate_tau()

                    continue

                vx = (
                    cmd['x']
                    * self.vx_scale
                )

                vy = (
                    cmd['y']
                    * self.vy_scale
                )

                wz = (
                    cmd['rate']
                    * self.yaw_scale
                )

                moving = (
                    cmd['motion'] == 'Go'
                    and cmd['movement']
                    == 'Stepping'
                    and (
                        abs(vx)
                        + abs(vy)
                        + abs(wz)
                    ) > 1e-5
                )

                compute_start = (
                    time.perf_counter()
                )

                # ======================================================
                # HEAVY CONTROL COMPUTATION
                #
                # This no longer runs in the
                # 100 Hz ROS timer.
                # ======================================================

                if moving:

                    tau = (
                        self.controller.walk(
                            MpcCommand(
                                vx=vx,
                                vy=vy,
                                yaw_rate=wz,
                                clearance=self.clearance,
                            )
                        )
                    )

                    stand = False

                else:

                    tau = (
                        self.controller.stand()
                    )

                    stand = True

                compute_ms = (
                    time.perf_counter()
                    - compute_start
                ) * 1000.0

                tau = np.asarray(
                    tau,
                    dtype=float,
                ).reshape(12)

                # ------------------------------------------------------
                # Gait diagnostics
                # ------------------------------------------------------

                if stand:

                    contacts = (
                        np.ones(
                            4,
                            dtype=bool,
                        )
                    )

                    phase = (
                        np.zeros(
                            4,
                            dtype=float,
                        )
                    )

                    t_stance = 0.0
                    t_swing = 0.0

                else:

                    contacts = np.asarray(
                        self.controller
                        .last_planned_contact,
                        dtype=bool,
                    ).reshape(4)

                    phase = np.asarray(
                        self.controller
                        .gait
                        .leg_phase(),
                        dtype=float,
                    ).reshape(4)

                    t_stance = float(
                        self.controller
                        .gait
                        .stance_period
                    )

                    t_swing = float(
                        self.controller
                        .gait
                        .swing_period
                    )

                # ------------------------------------------------------
                # Save diagnostics here while only
                # the worker touches controller/robot.
                # ------------------------------------------------------

                diag = {
                    'stand': stand,

                    'mode': str(
                        self.controller.last_mode
                    ),

                    'rpy': np.asarray(
                        self.estimator.rpy
                    ).copy(),

                    'v': np.asarray(
                        self.estimator
                        .body_velocity_world
                    ).copy(),

                    'forces': np.asarray(
                        self.controller
                        .last_forces
                    ).copy(),

                    'tau_raw': np.asarray(
                        self.controller
                        .last_tau_raw
                    ).copy(),

                    'tau_gravity': np.asarray(
                        self.controller
                        .last_tau_gravity
                    ).copy(),

                    'tau_jtf': np.asarray(
                        self.controller
                        .last_tau_jtf
                    ).copy(),

                    'tau_damping': np.asarray(
                        self.controller
                        .last_tau_damping
                    ).copy(),

                    'contacts': contacts.copy(),

                    'phase': phase.copy(),

                    't_stance': t_stance,

                    't_swing': t_swing,

                    'qp_status': str(
                        self.controller
                        .mpc
                        .last_status
                    ),

                    'z': float(
                        self.robot
                        .center_of_mass()[2]
                    ),

                    'worker_ms': compute_ms,
                }

                # Do not publish an old result if MPC
                # was disabled while worker was computing.
                if not self._mpc_enabled_cache:

                    self._invalidate_tau()

                    continue

                # ------------------------------------------------------
                # Atomic output update
                # ------------------------------------------------------

                with self._output_lock:

                    self._latest_tau[:] = tau

                    self._latest_tau_time = (
                        time.monotonic()
                    )

                    self._latest_diag = diag

                    self._tau_valid = True

                    self._worker_error = None

            except Exception as exc:

                with self._output_lock:

                    self._tau_valid = False

                    self._latest_tau[:] = 0.0

                    self._worker_error = (
                        repr(exc)
                    )

                # Prevent a failed worker from
                # spinning at 100% CPU.
                self._stop_event.wait(
                    0.02
                )

    # ==================================================================
    # Motor conversion
    # ==================================================================

    def _model_to_motor_q(
        self,
        q_model,
    ):

        q_model = np.asarray(
            q_model,
            dtype=float,
        ).reshape(12)

        return self.dir * (
            q_model
            + self.offset
        )

    def _model_to_motor_qd(
        self,
        qd_model,
    ):

        return self.dir * np.asarray(
            qd_model,
            dtype=float,
        ).reshape(12)

    def _model_to_motor_tau(
        self,
        tau_model,
    ):

        return self.dir * np.asarray(
            tau_model,
            dtype=float,
        ).reshape(12)

    # ==================================================================
    # Publish
    # ==================================================================

    def _publish_joint_command(
        self,
        q_model,
        qd_model,
        tau_model,
        kp,
        kd,
    ):

        msg = JointCommand()

        msg.header.stamp = (
            self.get_clock()
            .now()
            .to_msg()
        )

        msg.name = list(
            MOTOR_NAMES
        )

        msg.position = (
            self._model_to_motor_q(
                q_model
            ).tolist()
        )

        msg.velocity = (
            self._model_to_motor_qd(
                qd_model
            ).tolist()
        )

        msg.kp = (
            np.broadcast_to(
                np.asarray(
                    kp,
                    dtype=float,
                ),
                (12,),
            )
            .astype(float)
            .tolist()
        )

        msg.kd = (
            np.broadcast_to(
                np.asarray(
                    kd,
                    dtype=float,
                ),
                (12,),
            )
            .astype(float)
            .tolist()
        )

        msg.torque_ff = (
            self._model_to_motor_tau(
                tau_model
            ).tolist()
        )

        self.joint_pub.publish(
            msg
        )

    def _publish_motor_zero_pose(self):

        msg = JointCommand()

        msg.header.stamp = (
            self.get_clock()
            .now()
            .to_msg()
        )

        msg.name = list(
            MOTOR_NAMES
        )

        msg.position = (
            [0.0] * 12
        )

        msg.velocity = (
            [0.0] * 12
        )

        msg.kp = [
            float(
                self.get_parameter(
                    'pose_kp'
                ).value
            )
        ] * 12

        msg.kd = [
            float(
                self.get_parameter(
                    'pose_kd'
                ).value
            )
        ] * 12

        msg.torque_ff = (
            [0.0] * 12
        )

        self.joint_pub.publish(
            msg
        )

    def _publish_hold_current(self):

        with self._state_lock:

            if not self._have_joint:
                return

            q = (
                self._latest_q.copy()
            )

        self._publish_joint_command(
            q,
            np.zeros(12),
            np.zeros(12),

            float(
                self.get_parameter(
                    'disabled_hold_kp'
                ).value
            ),

            float(
                self.get_parameter(
                    'disabled_hold_kd'
                ).value
            ),
        )

    # ==================================================================
    # Special poses
    # ==================================================================

    def _special_pose(
        self,
        pose,
    ):

        if pose == '0deg':

            self._publish_motor_zero_pose()

            return True

        if pose == 'Zero':

            q = np.zeros(12)

        elif pose == 'Sit':

            q = np.radians(
                np.array(
                    [
                        0.0,
                        120.0,
                        -135.0,
                    ] * 4
                )
            )

        elif pose == 'Stand':

            q = (
                self.nominal_q.copy()
            )

        else:

            return False

        self._publish_joint_command(
            q,
            np.zeros(12),
            np.zeros(12),

            float(
                self.get_parameter(
                    'pose_kp'
                ).value
            ),

            float(
                self.get_parameter(
                    'pose_kd'
                ).value
            ),
        )

        return True

    # ==================================================================
    # Gait state
    # ==================================================================

    def _publish_gait_state(
        self,
        diag,
    ):

        msg = GaitState()

        stand = bool(
            diag['stand']
        )

        if stand:

            msg.stance = (
                [True] * 4
            )

            msg.phase = (
                [0.0] * 4
            )

            msg.gait = (
                'stand'
            )

            msg.t_stance = 0.0
            msg.t_swing = 0.0

        else:

            msg.stance = [
                bool(v)
                for v
                in diag['contacts']
            ]

            msg.phase = [
                float(v)
                for v
                in diag['phase']
            ]

            msg.gait = (
                'trot'
            )

            msg.t_stance = float(
                diag['t_stance']
            )

            msg.t_swing = float(
                diag['t_swing']
            )

        self.gait_pub.publish(
            msg
        )

    # ==================================================================
    # Debug
    # ==================================================================

    def _debug_log(
            self,
            tau,
            diag,
            output_age,
        ):

        now = time.monotonic()

        debug_hz = float(
            self.get_parameter(
             'debug_log_hz'
            ).value
        )

        # 0 이하이면 debug log 완전 비활성화
        if debug_hz <= 0.0:
            return

        if (
            now - self._last_debug_log
            < 1.0 / debug_hz
        ):
            return

        self._last_debug_log = now

        with self._state_lock:

            qhip_deg = np.degrees(
                self._latest_q[
                    [0, 3, 6, 9]
                ]
            )

        hip_idx = [
            0,
            3,
            6,
            9,
        ]

        tau_motor = (
            self._model_to_motor_tau(
                tau
            )
        )

        g = (
            diag['tau_gravity']
            [hip_idx]
        )

        j = (
            diag['tau_jtf']
            [hip_idx]
        )

        d = (
            diag['tau_damping']
            [hip_idx]
        )

        raw = (
            diag['tau_raw']
            [hip_idx]
        )

        out = (
            tau[hip_idx]
        )

        F = diag['forces']

        self.get_logger().info(
            'HIP TAU | '
            f'model '
            f'FL={tau[0]:+.3f} '
            f'FR={tau[3]:+.3f} '
            f'BL={tau[6]:+.3f} '
            f'BR={tau[9]:+.3f} | '
            f'motor '
            f'FL={tau_motor[0]:+.3f} '
            f'FR={tau_motor[3]:+.3f} '
            f'BL={tau_motor[6]:+.3f} '
            f'BR={tau_motor[9]:+.3f}'
        )

        self.get_logger().info(
            'HIP Q(model) | '
            f'FL={qhip_deg[0]:+.1f} '
            f'FR={qhip_deg[1]:+.1f} '
            f'BL={qhip_deg[2]:+.1f} '
            f'BR={qhip_deg[3]:+.1f}'
        )

        self.get_logger().info(
            'HIP BREAKDOWN | '
            f'G={np.round(g,3).tolist()} '
            f'JTF={np.round(j,3).tolist()} '
            f'D={np.round(d,3).tolist()} '
            f'RAW={np.round(raw,3).tolist()} '
            f'OUT={np.round(out,3).tolist()}'
        )

        self.get_logger().info(
            f'{diag["mode"]} | '
            f'rpy='
            f'{np.round(diag["rpy"],3).tolist()} '
            f'v='
            f'{np.round(diag["v"],3).tolist()} '
            f'Fz='
            f'{np.round(F[:,2],1).tolist()} '
            f'tau_max='
            f'{float(np.max(np.abs(tau))):.2f} '
            f'qp={diag["qp_status"]} | '
            f'z={diag["z"]:.3f}'
        )

        self.get_logger().info(
            'GRF | '
            f'FL={np.round(F[0],2).tolist()} '
            f'FR={np.round(F[1],2).tolist()} '
            f'BL={np.round(F[2],2).tolist()} '
            f'BR={np.round(F[3],2).tolist()}'
        )

        self.get_logger().info(
            'TAU RAW 12 | '
            f'{np.round(diag["tau_raw"],3).tolist()}'
        )

        self.get_logger().info(
            'TAU OUT 12 | '
            f'{np.round(tau,3).tolist()}'
        )

        worker_ms = float(
            diag['worker_ms']
        )

        worker_budget_ms = (
            1000.0
            / self.worker_rate
        )

        if worker_ms > worker_budget_ms:

            self.get_logger().warn(
                f'SLOW MPC WORKER | '
                f'{worker_ms:.1f} ms '
                f'(budget='
                f'{worker_budget_ms:.1f} ms) | '
                f'output_age='
                f'{output_age*1000:.1f} ms'
            )

    # ==================================================================
    # FAST 100 Hz LOOP
    # ==================================================================

    def _tick(self):

        tick_start = (
            time.perf_counter()
        )

        try:

            enabled = bool(
                self.get_parameter(
                    'mpc_enabled'
                ).value
            )

            # Worker reads this cache.
            self._mpc_enabled_cache = (
                enabled
            )

            # ----------------------------------------------------------
            # MPC disabled
            # ----------------------------------------------------------

            if not enabled:

                if self._was_enabled:

                    self._invalidate_tau()

                self._was_enabled = False

                self._publish_hold_current()

                return

            self._was_enabled = True

            # ----------------------------------------------------------
            # Feedback freshness
            # ----------------------------------------------------------

            state = (
                self._get_state_snapshot()
            )

            self.last_joint_age = (
                state['joint_age']
            )

            self.last_imu_age = (
                state['imu_age']
            )

            if not state['fresh']:

                now = time.monotonic()

                if (
                    now
                    - self._warn_time
                    > 1.0
                ):

                    self.get_logger().warn(
                        f'MPC waiting | '
                        f'joint_age='
                        f'{self.last_joint_age*1000:.1f} ms '
                        f'(limit='
                        f'{self.joint_stale*1000:.0f}) | '
                        f'imu_age='
                        f'{self.last_imu_age*1000:.1f} ms '
                        f'(limit='
                        f'{self.imu_stale*1000:.0f}) | '
                        f'joint='
                        f'{state["have_joint"]} | '
                        f'imu='
                        f'{state["have_imu"]}'
                    )

                    self._warn_time = now

                self._invalidate_tau()

                # Unlike the old code, do not
                # leave the bridge waiting.
                # Actively hold the current pose.
                self._publish_hold_current()

                return

            # ----------------------------------------------------------
            # Command
            # ----------------------------------------------------------

            cmd = (
                self._get_cmd_snapshot()
            )

            # ----------------------------------------------------------
            # Special pose
            # ----------------------------------------------------------

            if cmd['pose'] != 'Normal':

                self._invalidate_tau()

                self._special_pose(
                    cmd['pose']
                )

                return

            # ----------------------------------------------------------
            # Get latest worker torque
            # ----------------------------------------------------------

            now = time.monotonic()

            with self._output_lock:

                tau_valid = (
                    self._tau_valid
                )

                tau = (
                    self._latest_tau.copy()
                )

                tau_time = (
                    self._latest_tau_time
                )

                diag = (
                    self._latest_diag
                )

                worker_error = (
                    self._worker_error
                )

            # ----------------------------------------------------------
            # Worker exception
            # ----------------------------------------------------------

            if worker_error is not None:

                if (
                    now
                    - self._output_warn_time
                    > 1.0
                ):

                    self.get_logger().error(
                        'MPC worker error | '
                        f'{worker_error}'
                    )

                    self._output_warn_time = (
                        now
                    )

                self._publish_hold_current()

                return

            output_age = (
                now - tau_time
                if tau_valid
                else math.inf
            )

            # ----------------------------------------------------------
            # No valid / recent MPC output
            # ----------------------------------------------------------

            if (
                not tau_valid
                or diag is None
                or output_age
                > self.mpc_output_stale
            ):

                if (
                    now
                    - self._output_warn_time
                    > 1.0
                ):

                    if math.isfinite(
                        output_age
                    ):

                        age_text = (
                            f'{output_age*1000:.1f} ms'
                        )

                    else:

                        age_text = (
                            'none'
                        )

                    self.get_logger().warn(
                        'MPC output waiting | '
                        f'age={age_text} | '
                        f'limit='
                        f'{self.mpc_output_stale*1000:.0f} ms'
                    )

                    self._output_warn_time = (
                        now
                    )

                self._publish_hold_current()

                return

            # ==========================================================
            # FAST MOTOR COMMAND
            #
            # This is now lightweight and runs at 100 Hz.
            #
            # The most recently calculated MPC torque is held
            # between worker updates.
            # ==========================================================

            self._publish_joint_command(
                self.nominal_q,
                np.zeros(12),
                tau,

                float(
                    self.get_parameter(
                        'mpc_actuator_kp'
                    ).value
                ),

                float(
                    self.get_parameter(
                        'mpc_actuator_kd'
                    ).value
                ),
            )

            self._publish_gait_state(
                diag
            )

            self._debug_log(
                tau,
                diag,
                output_age,
            )

        finally:

            elapsed_ms = (
                time.perf_counter()
                - tick_start
            ) * 1000.0

            # This is the important number now.
            #
            # Ideally this should stay well under 10 ms.
            if elapsed_ms > 10.0:

                self.get_logger().warn(
                    f'SLOW FAST LOOP | '
                    f'{elapsed_ms:.1f} ms',
                    throttle_duration_sec=0.5,
                )

    # ==================================================================
    # Shutdown
    # ==================================================================

    def shutdown_worker(self):

        self._mpc_enabled_cache = False

        self._stop_event.set()

        if (
            hasattr(
                self,
                '_worker_thread',
            )
            and self._worker_thread.is_alive()
        ):

            self._worker_thread.join(
                timeout=1.0
            )


def main(args=None):

    rclpy.init(
        args=args
    )

    node = (
        QuattroPyMPCCommander()
    )

    try:

        rclpy.spin(
            node
        )

    except KeyboardInterrupt:

        pass

    finally:

        node.shutdown_worker()

        node.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == '__main__':
    main()