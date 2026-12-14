"""path_follower: interface-only placeholder; no robotic behavior."""
from snoopdog_interfaces.scaffold import run

def main():
    run('path_follower', publishers=[('geometry_msgs.msg:Twist', 'cmd_vel/nav')], subscriptions=[('nav_msgs.msg:Odometry', 'odometry/filtered'), ('nav_msgs.msg:Path', 'navigation/path')])
