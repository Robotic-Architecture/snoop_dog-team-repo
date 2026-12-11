"""Local ROS 2 simulation bridge test; requires Jazzy and robotics venv."""
import time
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState, Imu
from diagnostic_msgs.msg import DiagnosticArray
from snoop_bringup.state_bridge import StateBridge


def main():
    rclpy.init(); publisher=StateBridge(); receiver=Node('test_snoop_receiver'); received={}
    for typ,name in [(JointState,'joint_states'),(Imu,'imu/data_raw'),(DiagnosticArray,'diagnostics')]:
        receiver.create_subscription(typ,name,lambda msg,n=name:received.__setitem__(n,msg),
                                     qos_profile_sensor_data if typ!=DiagnosticArray else 10)
    executor=SingleThreadedExecutor();executor.add_node(publisher);executor.add_node(receiver)
    try:
        end=time.monotonic()+3
        while time.monotonic()<end and len(received)<3:executor.spin_once(timeout_sec=.1)
        assert set(received)=={'joint_states','imu/data_raw','diagnostics'}
        assert len(received['joint_states'].name)==len(received['joint_states'].position)==20
        assert received['imu/data_raw'].orientation_covariance[0]==-1
        status=received['diagnostics'].status[0]
        assert status.level == b'\x01' and 'Provisional' in status.message
        print('ROS simulation topics: PASS', sorted(received))
    finally:
        executor.shutdown();publisher.destroy_node();receiver.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
