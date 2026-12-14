"""ROS Twist to stock WAVEGO Pro serial commands; inactive unless enabled."""
import json
import math
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import String


def stock_command(linear_x, angular_z, threshold_linear=0.02, threshold_angular=0.05):
    """Firmware accepts integer directions; magnitudes are not metric speeds."""
    if not math.isfinite(linear_x) or not math.isfinite(angular_z):
        raise ValueError('non-finite command')
    fb = int(linear_x > threshold_linear) - int(linear_x < -threshold_linear)
    # The existing Gazebo stock-gait adapter uses the opposite turn sign.
    lr = int(angular_z < -threshold_angular) - int(angular_z > threshold_angular)
    return {'T': 111, 'FB': fb, 'LR': lr}


class WavegoDriver(Node):
    def __init__(self):
        super().__init__('wavego_driver')
        self.declare_parameter('enabled', False)
        self.declare_parameter('serial_port', '/dev/ttyAMA0')
        self.declare_parameter('command_timeout', 0.5)
        self.enabled = bool(self.get_parameter('enabled').value)
        self.timeout = float(self.get_parameter('command_timeout').value)
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError('command_timeout must be positive')
        self.port = None
        self.rx_buffer=bytearray()
        self.telemetry=self.create_publisher(String, 'hardware/serial_rx', 10)
        self.create_timer(.02,self.read_feedback)
        self.last_received = None
        self.last_command = (0, 0)
        if self.enabled:
            import serial
            self.port = serial.Serial(port=None, baudrate=115200, timeout=0,
                                      write_timeout=0.2, exclusive=True)
            self.port.dtr = False
            self.port.rts = False
            self.port.port = self.get_parameter('serial_port').value
            self.port.open()
            self.get_logger().warning('Stock serial driver enabled; velocity commands select discrete gait directions')
        else:
            self.get_logger().info('Stock serial driver inactive; serial port not opened')
        self.create_subscription(Twist, 'cmd_vel', self.receive, 10)
        self.create_timer(0.1, self.check_timeout)

    def read_feedback(self):
        if self.port is None: return
        self.rx_buffer.extend(self.port.read(min(self.port.in_waiting, 4096)))
        while b'\n' in self.rx_buffer:
            line, _, self.rx_buffer = self.rx_buffer.partition(b'\n')
            self.telemetry.publish(String(data=line.decode('utf-8',errors='replace').strip()))
        if len(self.rx_buffer)>65536: self.rx_buffer.clear()

    def send(self, command):
        payload = (json.dumps(command, separators=(',', ':')) + '\n').encode('ascii')
        if self.port.write(payload) != len(payload):
            raise IOError('short write to ESP32')
        self.last_command = (command['FB'], command['LR'])

    def receive(self, msg):
        if self.port is None:
            return
        try:
            cmd = stock_command(msg.linear.x, msg.angular.z)
        except ValueError:
            cmd = stock_command(0.0, 0.0)
        previous = self.last_command
        first = self.last_received is None
        self.send(cmd)
        if first or previous != self.last_command:
            self.get_logger().info(f"Stock command sent: FB={cmd['FB']} LR={cmd['LR']}")
        self.last_received = time.monotonic()

    def check_timeout(self):
        if self.port is not None and self.last_received is not None and self.last_command != (0, 0) and time.monotonic() - self.last_received > self.timeout:
            self.send(stock_command(0.0, 0.0))
            self.get_logger().warning('Command expired; sent stop to stock firmware')

    def close(self):
        if self.port is not None:
            try:
                self.send(stock_command(0.0, 0.0))
                self.port.flush()
            finally:
                self.port.close()


def main(args=None):
    rclpy.init(args=args); node = WavegoDriver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close(); node.destroy_node(); rclpy.try_shutdown()
