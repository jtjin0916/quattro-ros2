"""Real-robot PyMPC support for Quattro."""

from .centroidal_mpc import CentroidalMPC, LEG_KEYS
from .periodic_gait import PeriodicTrot
from .foothold_planner import FootholdPlanner
from .swing_trajectory import SwingTrajectory
from .real_robot_model import RealRobotModel, MOTOR_NAMES
from .state_estimator import BodyStateEstimator

__all__ = [
    'CentroidalMPC', 'LEG_KEYS', 'PeriodicTrot', 'FootholdPlanner',
    'SwingTrajectory', 'RealRobotModel', 'MOTOR_NAMES', 'BodyStateEstimator',
]
