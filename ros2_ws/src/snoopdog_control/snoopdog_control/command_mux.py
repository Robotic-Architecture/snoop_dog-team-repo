"""Minimal opt-in route for the open-loop mission."""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool
from snoopdog_control.banner import print_banner


class CommandMux(Node):
    def __init__(self):
        super().__init__('command_mux')
        print_banner()
        self.declare_parameter('enable_open_loop', False)
        self.declare_parameter('enable_navigation', False)
        self.enabled = self.get_parameter('enable_open_loop').value
        self.navigation = self.get_parameter('enable_navigation').value
        if self.enabled and self.navigation:
            raise ValueError('only one autonomous command source can be enabled')
        self.last = None
        self.publisher = self.create_publisher(Twist, 'cmd_vel', 10)
        self.create_subscription(Twist, 'cmd_vel/open_loop', self.receive, 10)
        # Reserved architecture inputs: no arbitration or safety semantics have
        # been implemented for these sources yet.
        self.create_subscription(Twist, 'cmd_vel/nav', self.receive_navigation, 10)
        self.create_subscription(Twist, 'cmd_vel/manual', self.receive_manual, 10)
        self.create_subscription(Bool, 'safety/state', lambda msg: None, 10)
        self.create_timer(.1, self.watchdog)

    def receive(self, msg):
        if self.enabled:
            self.last = self.get_clock().now().nanoseconds
            self.publisher.publish(msg)

    def receive_manual(self, msg):
        if not self.enabled and not self.navigation:
            self.last = self.get_clock().now().nanoseconds
            self.publisher.publish(msg)

    def receive_navigation(self, msg):
        if self.navigation:
            self.last = self.get_clock().now().nanoseconds
            self.publisher.publish(msg)

    def watchdog(self):
        if self.last is not None and self.get_clock().now().nanoseconds - self.last > 500_000_000:
            self.publisher.publish(Twist())


def main(args=None):
    rclpy.init(args=args); node = CommandMux()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.publisher.publish(Twist())
        node.destroy_node(); rclpy.try_shutdown()
