"""locomotion_controller: interface-only placeholder; no robotic behavior."""
from snoopdog_interfaces.scaffold import run

def main():
    run('locomotion_controller', publishers=[], subscriptions=[('geometry_msgs.msg:Twist', 'cmd_vel'), ('sensor_msgs.msg:JointState', 'joint_states'), ('sensor_msgs.msg:Imu', 'imu/data')])
