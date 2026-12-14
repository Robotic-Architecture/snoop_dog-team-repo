#!/usr/bin/env bash
# Use the Python interpreter selected by the caller, including an active venv.
set -eo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
export PYTHONPATH="${repo_dir}${PYTHONPATH:+:${PYTHONPATH}}"
cd "$repo_dir"
exec python3 -m colcon build \
  --base-paths ros2_ws/src --build-base ros2_ws/build --install-base ros2_ws/install "$@"
