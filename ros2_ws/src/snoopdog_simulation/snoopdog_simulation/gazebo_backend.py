"""gazebo_backend: interface-only placeholder; no robotic behavior."""
from snoopdog_interfaces.scaffold import run

def main():
    run('gazebo_backend', publishers=[], subscriptions=[])
