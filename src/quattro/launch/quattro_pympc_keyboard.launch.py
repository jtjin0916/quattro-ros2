import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('quattro')
    mpc = os.path.join(pkg, 'config', 'mpc_params.yaml')
    canp = os.path.join(pkg, 'config', 'socketcan_mpc_params.yaml')
    calib = os.path.join(pkg, 'config', 'quattro_servo_calib.yaml')

    return LaunchDescription([
        Node(package='quattro', executable='keyboard_teleop', name='quattro_keyboard', output='screen'),
        Node(
            package='quattro', executable='quattro_sm', name='quattro_sm', output='screen',
            parameters=[{'publish_hz': 100.0, 'timeout_sec': 1.0}],
        ),
        Node(package='quattro', executable='bno085_node', name='bno085_node', output='screen'),
        Node(
            package='quattro', executable='quattro_socketcan_bridge',
            name='quattro_socketcan_bridge', output='screen', parameters=[canp],
        ),
        Node(
            package='quattro', executable='quattro_pympc_commander',
            name='quattro_pympc_commander', output='screen', parameters=[mpc, calib],
        ),
    ])
