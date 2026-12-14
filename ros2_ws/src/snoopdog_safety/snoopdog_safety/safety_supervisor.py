"""safety_supervisor: interface-only placeholder; no robotic behavior."""
from snoopdog_interfaces.scaffold import run

def main():
    run('safety_supervisor', publishers=[('std_msgs.msg:Bool', 'safety/state')], subscriptions=[('sensor_msgs.msg:BatteryState', 'battery_state')])
