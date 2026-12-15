"""Simulate a front-camera outage without stopping the Gazebo sensor."""
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Bool


class CameraGate(Node):
    def __init__(self):
        super().__init__('camera_gate')
        self.enabled = True
        self.publisher = self.create_publisher(Image, 'camera/front/image_raw', qos_profile_sensor_data)
        self.create_subscription(Image, 'camera/front/sim_raw', self.image, qos_profile_sensor_data)
        self.create_subscription(Bool, 'camera/front/enabled', self.set_enabled, 10)

    def set_enabled(self, msg):
        if self.enabled != msg.data:
            self.enabled = msg.data
            self.get_logger().info('Camera simulated %s' % ('on' if self.enabled else 'off'))

    def image(self, msg):
        if self.enabled:
            self.publisher.publish(msg)
            return
        blank = Image()
        blank.header = msg.header
        blank.height = msg.height
        blank.width = msg.width
        blank.encoding = msg.encoding
        blank.is_bigendian = msg.is_bigendian
        blank.step = msg.step
        blank.data = bytes(len(msg.data))
        self.publisher.publish(blank)


def main(args=None):
    rclpy.init(args=args)
    node = CameraGate()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
