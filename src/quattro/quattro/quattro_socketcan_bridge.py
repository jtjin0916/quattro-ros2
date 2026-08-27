#!/usr/bin/env python3
"""SocketCAN backend for Quattro GIM6010 motors.

This is the Raspberry-Pi/CAN-HAT counterpart of `quattro_serial_bridge.py`.
It consumes the same `quattro_msgs/JointCommand` interface and publishes the
same `sensor_msgs/JointState` feedback, so the high-level PyMPC controller does
not care whether the backend is SocketCAN or Teensy.

JointCommand coordinates are MOTOR coordinates, matching the existing
quattro_commander -> JointCommand -> Teensy path.  Calibration is therefore
handled by the high-level controller/state adapter, not here.
"""
from __future__ import annotations

import math
import struct
import time

import can
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from quattro_msgs.msg import JointCommand

CMD_SET_AXIS_STATE      = 0x007
CMD_MIT_CONTROL         = 0x008
CMD_ENCODER_ESTIMATES   = 0x009
CMD_SET_CONTROLLER_MODE = 0x00B
CMD_SET_LIMITS          = 0x00F
CMD_CLEAR_ERRORS        = 0x018

AXIS_STATE_IDLE = 1
AXIS_STATE_CLOSED_LOOP_CONTROL = 8
CONTROL_MODE_POSITION = 3
INPUT_MODE_MIT = 9

P_MIN, P_MAX = -12.5, 12.5
V_MIN, V_MAX = -65.0, 65.0
KP_MIN, KP_MAX = 0.0, 500.0
KD_MIN, KD_MAX = 0.0, 5.0
T_MIN, T_MAX = -50.0, 50.0
GIM_GEAR_RATIO = 8.0

JOINT_NAMES = [
    'motor_front_left_hip', 'motor_front_left_upper_leg', 'motor_front_left_lower_leg',
    'motor_front_right_hip', 'motor_front_right_upper_leg', 'motor_front_right_lower_leg',
    'motor_back_left_hip', 'motor_back_left_upper_leg', 'motor_back_left_lower_leg',
    'motor_back_right_hip', 'motor_back_right_upper_leg', 'motor_back_right_lower_leg',
]
NAME_TO_ID = {n: i for i, n in enumerate(JOINT_NAMES)}


def float_to_uint(x, x_min, x_max, bits):
    x = max(x_min, min(x_max, float(x)))
    return int((x - x_min) * ((1 << bits) - 1) / (x_max - x_min))


def uint_to_float(x, x_min, x_max, bits):
    return float(x) * (x_max - x_min) / ((1 << bits) - 1) + x_min


def parse_mit_feedback(data: bytes):
    if len(data) < 6:
        raise ValueError('MIT feedback needs at least 6 bytes')
    motor_id = int(data[0])
    p = (data[1] << 8) | data[2]
    v = (data[3] << 4) | (data[4] >> 4)
    t = ((data[4] & 0xF) << 8) | data[5]
    return (
        motor_id,
        uint_to_float(p, P_MIN, P_MAX, 16),
        uint_to_float(v, V_MIN, V_MAX, 12),
        uint_to_float(t, T_MIN, T_MAX, 12),
    )


def make_mit_data(p, v, kp, kd, tau):
    pi = float_to_uint(p, P_MIN, P_MAX, 16)
    vi = float_to_uint(v, V_MIN, V_MAX, 12)
    kpi = float_to_uint(kp, KP_MIN, KP_MAX, 12)
    kdi = float_to_uint(kd, KD_MIN, KD_MAX, 12)
    ti = float_to_uint(tau, T_MIN, T_MAX, 12)
    return bytes([
        (pi >> 8) & 0xFF,
        pi & 0xFF,
        (vi >> 4) & 0xFF,
        ((vi & 0xF) << 4) | ((kpi >> 8) & 0xF),
        kpi & 0xFF,
        (kdi >> 4) & 0xFF,
        ((kdi & 0xF) << 4) | ((ti >> 8) & 0xF),
        ti & 0xFF,
    ])


class QuattroSocketCANBridge(Node):
    def __init__(self):
        super().__init__('quattro_socketcan_bridge')
        self.declare_parameter('can_interface_0', 'can0')
        self.declare_parameter('can_interface_1', 'can1')
        self.declare_parameter('bitrate', 500000)
        self.declare_parameter('tx_rate_hz', 100.0)
        self.declare_parameter('current_limit_a', 10.0)
        self.declare_parameter('velocity_limit_rad_s', 50.0)
        self.declare_parameter('command_timeout_sec', 0.30)
        self.declare_parameter('feedback_stale_sec', 0.10)
        self.declare_parameter('watchdog_kp', 5.0)
        self.declare_parameter('watchdog_kd', 0.5)
        self.declare_parameter('sync_on_start', True)

        self.if0 = str(self.get_parameter('can_interface_0').value)
        self.if1 = str(self.get_parameter('can_interface_1').value)
        self.bitrate = int(self.get_parameter('bitrate').value)
        self.tx_rate_hz = float(self.get_parameter('tx_rate_hz').value)
        self.current_limit = float(self.get_parameter('current_limit_a').value)
        self.velocity_limit = float(self.get_parameter('velocity_limit_rad_s').value)
        self.command_timeout = float(self.get_parameter('command_timeout_sec').value)
        self.feedback_stale = float(self.get_parameter('feedback_stale_sec').value)
        self.watchdog_kp = float(self.get_parameter('watchdog_kp').value)
        self.watchdog_kd = float(self.get_parameter('watchdog_kd').value)
        self.sync_on_start = bool(self.get_parameter('sync_on_start').value)

        self.bus0 = self._open_bus(self.if0)
        self.bus1 = self._open_bus(self.if1)

        self.pos = [0.0] * 12
        self.vel = [0.0] * 12
        self.tau = [0.0] * 12
        self.valid = [False] * 12
        self.stamp = [0.0] * 12
        self.cmd = [dict(q=0.0, qd=0.0, kp=0.0, kd=0.0, tau=0.0) for _ in range(12)]
        self.last_cmd_time = 0.0
        self.have_cmd = False
        self.timeout_active = False
        self.hold_pos = [0.0] * 12
        self.hold_valid = [False] * 12

        self._initialize_motors()
        if self.sync_on_start:
            self._sync_encoder_estimates(0.8)

        self.sub = self.create_subscription(
            JointCommand, '/quattro/joint_command', self._on_command, 1
        )
        self.pub = self.create_publisher(JointState, '/joint_states', 10)
        self.timer = self.create_timer(1.0 / max(self.tx_rate_hz, 1.0), self._tick)
        self.get_logger().info(
            f'SocketCAN bridge ready: {self.if0}(0-5), {self.if1}(6-11), '
            f'{self.tx_rate_hz:.0f} Hz, current_limit={self.current_limit:.1f} A'
        )

    def _open_bus(self, channel):
        try:
            try:
                return can.interface.Bus(channel=channel, interface='socketcan', bitrate=self.bitrate)
            except TypeError:
                return can.interface.Bus(channel=channel, bustype='socketcan', bitrate=self.bitrate)
        except Exception as exc:
            raise RuntimeError(f'Could not open {channel}: {exc}') from exc

    def _bus(self, motor_id):
        return self.bus0 if motor_id < 6 else self.bus1

    def _send_raw(self, motor_id, cmd_id, data=b''):
        msg = can.Message(
            arbitration_id=(int(motor_id) << 5) | int(cmd_id),
            data=data,
            is_extended_id=False,
        )
        self._bus(motor_id).send(msg)

    def _initialize_motors(self):
        for i in range(12):
            self._send_raw(i, CMD_CLEAR_ERRORS); time.sleep(0.01)
            self._send_raw(i, CMD_SET_LIMITS, struct.pack('<ff', self.velocity_limit, self.current_limit)); time.sleep(0.01)
            self._send_raw(i, CMD_SET_CONTROLLER_MODE, struct.pack('<II', CONTROL_MODE_POSITION, INPUT_MODE_MIT)); time.sleep(0.01)
            self._send_raw(i, CMD_SET_AXIS_STATE, struct.pack('<I', AXIS_STATE_CLOSED_LOOP_CONTROL)); time.sleep(0.01)

    def _sync_encoder_estimates(self, duration):
        self.get_logger().info('Synchronizing encoder estimates before MIT TX...')
        end = time.monotonic() + float(duration)
        while time.monotonic() < end:
            for i in range(12):
                self._send_raw(i, CMD_ENCODER_ESTIMATES)
            time.sleep(0.015)
            self._drain_can(accept_encoder=True)
        count = sum(self.valid)
        self.get_logger().info(f'Encoder sync: {count}/12 joints observed')

    def _on_command(self, msg: JointCommand):
        n = len(msg.name)
        arrays = [msg.position, msg.velocity, msg.kp, msg.kd, msg.torque_ff]
        if n == 0 or any(len(a) != n for a in arrays):
            self.get_logger().error('Malformed JointCommand arrays', throttle_duration_sec=1.0)
            return
        seen = set()
        try:
            for j, name in enumerate(msg.name):
                i = NAME_TO_ID[name]
                if i in seen:
                    raise ValueError(f'duplicate joint {name}')
                seen.add(i)
                self.cmd[i] = dict(
                    q=float(msg.position[j]), qd=float(msg.velocity[j]),
                    kp=float(msg.kp[j]), kd=float(msg.kd[j]), tau=float(msg.torque_ff[j]),
                )
        except Exception as exc:
            self.get_logger().error(f'JointCommand rejected: {exc}', throttle_duration_sec=1.0)
            return
        self.last_cmd_time = time.monotonic()
        self.have_cmd = True

    def _send_mit(self, i, c):
        self._send_raw(i, CMD_MIT_CONTROL, make_mit_data(c['q'], c['qd'], c['kp'], c['kd'], c['tau']))

    def _drain_can(self, accept_encoder=False):
        now = time.monotonic()
        for bus in (self.bus0, self.bus1):
            msg = bus.recv(timeout=0)
            while msg is not None:
                node_id = int(msg.arbitration_id >> 5)
                cmd_id = int(msg.arbitration_id & 0x1F)
                if 0 <= node_id < 12 and cmd_id == CMD_MIT_CONTROL and len(msg.data) >= 6:
                    _, q, qd, tau = parse_mit_feedback(bytes(msg.data))
                    self.pos[node_id] = q
                    self.vel[node_id] = qd
                    self.tau[node_id] = tau
                    self.valid[node_id] = True
                    self.stamp[node_id] = now
                elif accept_encoder and 0 <= node_id < 12 and cmd_id == CMD_ENCODER_ESTIMATES and len(msg.data) == 8:
                    turns, turns_s = struct.unpack('<ff', bytes(msg.data))
                    self.pos[node_id] = turns * 2.0 * math.pi / GIM_GEAR_RATIO
                    self.vel[node_id] = turns_s * 2.0 * math.pi / GIM_GEAR_RATIO
                    self.tau[node_id] = 0.0
                    self.valid[node_id] = True
                    self.stamp[node_id] = now
                msg = bus.recv(timeout=0)

    def _safe_command(self, i, now):
        if self.hold_valid[i]:
            return dict(q=self.hold_pos[i], qd=0.0, kp=self.watchdog_kp, kd=self.watchdog_kd, tau=0.0)
        return dict(q=0.0, qd=0.0, kp=0.0, kd=0.0, tau=0.0)

    def _publish_feedback(self, now):
        if not all(self.valid):
            return
        if any((now - self.stamp[i]) > self.feedback_stale for i in range(12)):
            return
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(JOINT_NAMES)
        msg.position = list(self.pos)
        msg.velocity = list(self.vel)
        msg.effort = list(self.tau)
        self.pub.publish(msg)

    def _tick(self):
        self._drain_can()
        now = time.monotonic()
        fresh_cmd = self.have_cmd and (now - self.last_cmd_time) <= self.command_timeout
        if not fresh_cmd and not self.timeout_active:
            for i in range(12):
                fresh_fb = self.valid[i] and (now - self.stamp[i]) <= self.feedback_stale
                self.hold_valid[i] = bool(fresh_fb)
                if fresh_fb:
                    self.hold_pos[i] = self.pos[i]
            self.timeout_active = True
        elif fresh_cmd and self.timeout_active:
            self.timeout_active = False

        for i in range(12):
            self._send_mit(i, self.cmd[i] if fresh_cmd else self._safe_command(i, now))
        # GIM replies to MIT commands immediately; pick up replies in this tick.
        self._drain_can()
        self._publish_feedback(time.monotonic())

    def destroy_node(self):
        try:
            for i in range(12):
                try:
                    self._send_raw(i, CMD_SET_AXIS_STATE, struct.pack('<I', AXIS_STATE_IDLE))
                except Exception:
                    pass
            for b in (getattr(self, 'bus0', None), getattr(self, 'bus1', None)):
                if b is not None:
                    b.shutdown()
        finally:
            return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = QuattroSocketCANBridge()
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
