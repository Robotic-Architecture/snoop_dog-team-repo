"""state_estimator: interface-only placeholder; no robotic behavior."""
from snoopdog_interfaces.scaffold import run

def main():
    run('state_estimator', publishers=[('nav_msgs.msg:Odometry', 'odometry/filtered')], subscriptions=[('geometry_msgs.msg:PoseWithCovarianceStamped', 'localization/aruco_pose'), ('sensor_msgs.msg:Imu', 'imu/data'), ('sensor_msgs.msg:JointState', 'joint_states')])
