"""Launch simulation bridge plus TF publisher and verify the namespaced tree."""
import os
import signal
import subprocess
import sys
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from tf2_msgs.msg import TFMessage


def main():
    proc=subprocess.Popen([sys.executable,'/opt/ros/jazzy/bin/ros2','launch','snoop_bringup',
                           'simulation.launch.py','namespace:=snoop'],start_new_session=True)
    rclpy.init(); node=Node('snoop_launch_smoke'); state={}; transforms={}
    node.create_subscription(JointState,'/snoop/joint_states',lambda msg:state.__setitem__('joint',msg),qos_profile_sensor_data)
    def tf_callback(msg):
        for t in msg.transforms:transforms[t.child_frame_id]=t.header.frame_id
    node.create_subscription(TFMessage,'/tf',tf_callback,qos_profile_sensor_data)
    try:
        until=time.monotonic()+10
        while time.monotonic()<until and (len(transforms)<20 or 'joint' not in state):
            if proc.poll() is not None:raise RuntimeError('ROS launch exited early')
            rclpy.spin_once(node,timeout_sec=.1)
        assert 'joint' in state, 'joint_states not received; check state_bridge startup and its Python interpreter'
        assert len(state['joint'].name)==20
        assert len(transforms)==20, f'only {len(transforms)} TF frames: {transforms}'
        assert all(child.startswith('snoop/') and parent.startswith('snoop/') for child,parent in transforms.items())
        for child in transforms:
            visited=set(); frame=child
            while frame in transforms:
                assert frame not in visited, f'TF cycle: {frame}'
                visited.add(frame);frame=transforms[frame]
            assert frame=='snoop/base_link'
        print('ROS launch and TF tree: PASS, 20 joints and frames')
    finally:
        node.destroy_node();rclpy.shutdown()
        os.killpg(proc.pid,signal.SIGINT)
        try:proc.wait(timeout=8)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=5)


if __name__=='__main__':main()
