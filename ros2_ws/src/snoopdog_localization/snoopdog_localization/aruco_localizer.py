"""aruco_localizer: interface-only placeholder; no robotic behavior."""
from snoopdog_interfaces.scaffold import run

def main():
    run('aruco_localizer', publishers=[('geometry_msgs.msg:PoseWithCovarianceStamped', 'localization/aruco_pose')], subscriptions=[])
