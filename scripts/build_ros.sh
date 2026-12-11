#!/usr/bin/env bash
# Build with the user's existing robotics interpreter, not /usr/bin/colcon's
# system-Python shebang. This controls Python entrypoint shebangs in install/.
set -eo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source /home/adembch/venvs/robotics/bin/activate
source /opt/ros/jazzy/setup.bash
export PYTHONPATH="${repo_dir}${PYTHONPATH:+:${PYTHONPATH}}"
cd "$repo_dir"
exec /home/adembch/venvs/robotics/bin/python -m colcon build \
  --base-paths ros2_ws/src --build-base ros2_ws/build --install-base ros2_ws/install "$@"
