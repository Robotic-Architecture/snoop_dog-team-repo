"""Measure simulation-only servo target tracking during a forward command."""
import time
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from simulation.geometry import RADIANS_PER_TICK
from simulation.telemetry import SIGNS
from simulation.build_model import NOMINAL, ROOT
import yaml


def main():
    zero=yaml.safe_load((ROOT/'calibration/servos.yaml').read_text())['zero_ticks']
    qref=np.asarray(SIGNS)*(np.asarray(NOMINAL)-zero)*RADIANS_PER_TICK
    rclpy.init();node=Node('simulation_tracking_probe');state={};goals=[None]*12;errors=[];heights=[]
    def joint(msg):
        measured={name.split('::')[-1]:pos for name,pos in zip(msg.name,msg.position)}
        if all(x is not None for x in goals) and all(f'motor_{i}' in measured for i in range(12)):
            errors.append([abs(goals[i]-(measured[f'motor_{i}']-qref[i])) for i in range(12)])
    def odom(msg):state['odom']=msg;heights.append(msg.pose.pose.position.z)
    node.create_subscription(JointState,'/snoop/joint_states',joint,10)
    node.create_subscription(Odometry,'/model/snoop/odometry',odom,10)
    node.create_subscription(Clock,'/clock',lambda m:state.update(t=m.clock.sec+m.clock.nanosec*1e-9),10)
    for i in range(12):
        node.create_subscription(Float64,f'/snoop/motor_{i}/cmd_pos',lambda msg,j=i:goals.__setitem__(j,msg.data),10)
    pub=node.create_publisher(Twist,'/snoop/cmd_vel',10)
    try:
        deadline=time.monotonic()+15
        while time.monotonic()<deadline and (len(state)<2 or any(x is None for x in goals)):
            rclpy.spin_once(node,timeout_sec=.05)
        if len(state)<2 or any(x is None for x in goals):raise RuntimeError('simulation topics not ready')
        start=state['t'];start_x=state['odom'].pose.pose.position.x
        wall=time.monotonic();twist=Twist();twist.linear.x=.1
        errors.clear();heights.clear()
        while state['t']-start<3 and time.monotonic()-wall<15:
            pub.publish(twist);rclpy.spin_once(node,timeout_sec=.02)
        pub.publish(Twist())
        err=np.asarray(errors)
        if len(err)<20:raise RuntimeError('insufficient joint samples')
        print('samples',len(err),'simulated_seconds',round(state['t']-start,2),
              'delta_x_m',round(state['odom'].pose.pose.position.x-start_x,4),
              'min_z_m',round(min(heights),4),
              'final_z_m',round(state['odom'].pose.pose.position.z,4))
        for i in range(12):print(f'motor_{i}: p95_error_rad={np.percentile(err[:,i],95):.3f} max_error_rad={np.max(err[:,i]):.3f}')
    finally:
        pub.publish(Twist());node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
