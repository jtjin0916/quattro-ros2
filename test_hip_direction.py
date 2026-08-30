#!/usr/bin/env python3

import math
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from quattro_msgs.msg import JointCommand


JOINT_NAMES = [
    'motor_front_left_hip',
    'motor_front_left_upper_leg',
    'motor_front_left_lower_leg',

    'motor_front_right_hip',
    'motor_front_right_upper_leg',
    'motor_front_right_lower_leg',

    'motor_back_left_hip',
    'motor_back_left_upper_leg',
    'motor_back_left_lower_leg',

    'motor_back_right_hip',
    'motor_back_right_upper_leg',
    'motor_back_right_lower_leg',
]


class HipDirectionTest(Node):

    def __init__(self):
        super().__init__('hip_direction_test')

        self.pub = self.create_publisher(
            JointCommand,
            '/quattro/joint_command',
            10
        )

        self.sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_cb,
            10
        )

        self.start_q = None
        self.start_time = None

        # 현재 calibration.direction
        self.direction = [
            1, -1, -1,
            1,  1,  1,
            1, -1, -1,
            1,  1,  1
        ]

        # model 좌표에서 +3도만 테스트
        self.delta_model = math.radians(3.0)

        self.timer = self.create_timer(0.02, self.tick)  # 50 Hz

    def joint_cb(self, msg):
        if self.start_q is not None:
            return

        idx = {name: i for i, name in enumerate(msg.name)}

        if not all(name in idx for name in JOINT_NAMES):
            return

        self.start_q = [
            msg.position[idx[name]]
            for name in JOINT_NAMES
        ]

        self.start_time = time.monotonic()

        self.get_logger().info('Captured current joint positions.')
        self.get_logger().info(
            f'BL hip start = {self.start_q[6]:+.4f} rad, '
            f'BR hip start = {self.start_q[9]:+.4f} rad'
        )

    def tick(self):

        if self.start_q is None:
            return

        elapsed = time.monotonic() - self.start_time

        q = self.start_q.copy()

        # 0~2초 : 현재 자세 유지
        # 2~4초 : rear hip model +3 deg
        # 4초 이후 : 다시 원래 위치
        if 2.0 <= elapsed < 4.0:

            # q_motor 변화량 = direction * q_model 변화량
            q[6] += self.direction[6] * self.delta_model   # BL hip
            q[9] += self.direction[9] * self.delta_model   # BR hip

        msg = JointCommand()

        msg.name = JOINT_NAMES
        msg.position = q
        msg.velocity = [0.0] * 12

        # 너무 세지 않게
        msg.kp = [3.0] * 12
        msg.kd = [0.3] * 12
        msg.torque_ff = [0.0] * 12

        self.pub.publish(msg)

        if elapsed >= 6.0:
            self.get_logger().info('Test finished.')
            rclpy.shutdown()


def main():
    rclpy.init()
    node = HipDirectionTest()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
