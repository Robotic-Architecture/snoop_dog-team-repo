"""aruco_detector: interface-only placeholder; no robotic behavior."""
from snoopdog_interfaces.scaffold import run

def main():
    run('aruco_detector', publishers=[], subscriptions=[('sensor_msgs.msg:Image', 'camera/front/image_raw'), ('sensor_msgs.msg:Image', 'camera/turret/image_raw')])
