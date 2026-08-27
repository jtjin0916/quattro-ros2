#!/bin/bash

source /opt/ros/jazzy/setup.bash
source "$(dirname "${BASH_SOURCE[0]}")/.venv/bin/activate"

export PYTHONNOUSERSITE=1
export PYTHONPATH="$VIRTUAL_ENV/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"

source "$(dirname "${BASH_SOURCE[0]}")/install/setup.bash"

echo "[PyMPC] ROS2 + venv environment loaded"
python -c "import numpy, scipy, osqp; print('numpy', numpy.__version__, '| scipy', scipy.__version__, '| osqp', osqp.__version__)"
