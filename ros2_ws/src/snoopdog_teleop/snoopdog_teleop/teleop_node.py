"""teleop_node: interface-only placeholder; no robotic behavior."""
from snoopdog_interfaces.scaffold import run

def main():
    run('teleop_node', publishers=[('geometry_msgs.msg:Twist', 'cmd_vel/manual')], subscriptions=[])
