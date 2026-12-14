"""camera_turret: interface-only placeholder; no robotic behavior."""
from snoopdog_interfaces.scaffold import run

def main():
    run('camera_turret', publishers=[('sensor_msgs.msg:Image', 'camera/turret/image_raw'), ('sensor_msgs.msg:CameraInfo', 'camera/turret/camera_info')], subscriptions=[])
