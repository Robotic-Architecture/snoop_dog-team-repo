"""Publish the fixed nominal visualization pose of the Gazebo mobile proxy."""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from simulation.geometry import RADIANS_PER_TICK
from simulation.telemetry import SIGNS
from simulation.build_model import NOMINAL, ROOT
import yaml


class ArenaJointStates(Node):
    def __init__(self):
        super().__init__('arena_joint_states')
        zero=yaml.safe_load((ROOT/'calibration/servos.yaml').read_text())['zero_ticks']
        self.names=[f'motor_{i}' for i in range(12)]+[f'passive_{i}_{part}' for i in range(4) for part in ('rod','shank')]
        self.positions=[SIGNS[i]*(NOMINAL[i]-zero[i])*RADIANS_PER_TICK for i in range(12)]+[0.]*8
        self.publisher=self.create_publisher(JointState,'joint_states',10)
        self.timer=self.create_timer(.05,self.tick)
        self.get_logger().warning('Gazebo mobile proxy: leg visualization is fixed, not walking dynamics')

    def tick(self):
        msg=JointState();msg.header.stamp=self.get_clock().now().to_msg()
        msg.name=self.names;msg.position=self.positions;self.publisher.publish(msg)


def main(args=None):
    rclpy.init(args=args);node=ArenaJointStates()
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:node.destroy_node();rclpy.try_shutdown()
