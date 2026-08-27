#!/usr/bin/env python3
"""Offline URDF/Jacobian sanity check. Does not open CAN or command motors."""
import os
import numpy as np
from ament_index_python.packages import get_package_share_directory
from quattro.mpc.real_robot_model import RealRobotModel, LEG_KEYS


def main():
    urdf = os.path.join(get_package_share_directory('quattro_description'), 'urdf', 'quattro.urdf')
    model = RealRobotModel(urdf)
    q = np.array([0.0, 0.89867054, -1.53223802] * 4, dtype=float)
    print('URDF:', urdf)
    print('total mass:', model.total_mass())
    print('COM body:', model.com_body(q))
    print('composite inertia body:\n', model.composite_inertia_body(q))
    print('feet body:')
    for leg, p in model.foot_positions_body(q).items():
        print(' ', leg, p)
    print('Jacobian max abs error vs finite difference:')
    for leg in LEG_KEYS:
        print(' ', leg, model.validate_foot_jacobian(leg, q))
    print('gravity bias torque:', model.gravity_bias_torques(q, np.eye(3)))


if __name__ == '__main__':
    main()
