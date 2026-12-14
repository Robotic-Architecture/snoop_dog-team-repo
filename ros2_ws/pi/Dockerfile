FROM ros:jazzy-ros-base
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3-serial python3-opencv ros-jazzy-robot-state-publisher && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
