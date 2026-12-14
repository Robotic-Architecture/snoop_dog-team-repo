"""Executable placeholders: declare contracts but never synthesize data."""
from importlib import import_module
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

def _message(spec):
    module, name = spec.split(':', 1)
    return getattr(import_module(module), name)

def run(name, publishers=(), subscriptions=()):
    rclpy.init()
    node = Node(name)
    handles = []
    try:
        for message, topic in publishers:
            handles.append(node.create_publisher(_message(message), topic, 10))
        for message, topic in subscriptions:
            qos = qos_profile_sensor_data if message in ('sensor_msgs.msg:Image', 'sensor_msgs.msg:Imu') else 10
            handles.append(node.create_subscription(_message(message), topic, lambda msg: None, qos))
        node.get_logger().info('Architecture placeholder: functionality is not implemented.')
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
