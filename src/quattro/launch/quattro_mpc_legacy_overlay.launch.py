import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('quattro')
    params = os.path.join(pkg, 'config', 'mpc_legacy_overlay_params.yaml')
    # This launch deliberately starts ONLY the overlay. Start your existing,
    # known-working commander + mit_publisher_ros2 stack separately first.
    return LaunchDescription([
        Node(
            package='quattro', executable='quattro_mpc_legacy_overlay',
            name='quattro_mpc_legacy_overlay', output='screen', parameters=[params],
        )
    ])
