"""Timed rectangular arena mission. No pose, odometry, IMU or perception input."""
import math
import json

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import String


class OpenLoopController(Node):
    def __init__(self):
        super().__init__('open_loop_controller')
        for name, value in (('enabled', False), ('side_length', 1.56), ('side_width', 0.98),
                            ('sequence_file', ''),
                            ('linear_speed', 0.1), ('angular_speed', 0.8),
                            ('translation_duration', 0.0), ('rotation_duration', 0.0),
                            ('translation_time_factor', 0.8), ('rotation_time_factor', 0.713014),
                            ('settle_duration', 0.5), ('startup_duration', 3.0)):
            self.declare_parameter(name, value)
        p = lambda name: self.get_parameter(name).value
        self.enabled = bool(p('enabled'))
        side, linear, angular = float(p('side_length')), float(p('linear_speed')), float(p('angular_speed'))
        width = float(p('side_width'))
        trans, rot = float(p('translation_duration')), float(p('rotation_duration'))
        translation_factor, rotation_factor = float(p('translation_time_factor')), float(p('rotation_time_factor'))
        settle, startup = float(p('settle_duration')), float(p('startup_duration'))
        if not all(math.isfinite(v) for v in (side, width, linear, angular, translation_factor, rotation_factor, trans, rot, settle, startup)) or side <= 0 or width <= 0 or linear <= 0 or angular <= 0 or min(translation_factor, rotation_factor) <= 0 or min(trans, rot, settle, startup) < 0:
            raise ValueError('Speeds and side length must be positive; durations cannot be negative')
        rot = rot or (math.pi / 2) / angular * rotation_factor
        self.linear, self.angular = linear, angular
        self.steps = [('startup', startup, 0, 0)]
        for i in range(1, 5):
            duration = trans or (side if i % 2 else width) / linear * translation_factor
            self.steps.extend([(f'side_{i}', duration, linear, 0), (f'settle_side_{i}', settle, 0, 0),
                               (f'turn_{i}', rot, 0, angular), (f'settle_turn_{i}', settle, 0, 0)])
        sequence_file = str(p('sequence_file'))
        if sequence_file:
            with open(sequence_file, encoding='utf-8') as stream:
                recording = json.load(stream)
            if recording.get('version') != 1 or not isinstance(recording.get('segments'), list) or not recording['segments']:
                raise ValueError('invalid recording format')
            self.steps = [('startup', startup, 0.0, 0.0)]
            for index, segment in enumerate(recording['segments'], 1):
                duration = float(segment['duration_s']); x = float(segment['linear_x']); z = float(segment['angular_z'])
                if not all(math.isfinite(v) for v in (duration, x, z)) or duration <= 0 or abs(x) > 0.2 or abs(z) > 1.0 or duration > 600:
                    raise ValueError(f'invalid recording segment {index}')
                self.steps.append((f'recorded_{index}', duration, x, z))
        self.index = 0
        self.started_ns = None
        self.last_phase = None
        self.publisher = self.create_publisher(Twist, 'cmd_vel/open_loop', 10)
        self.phase_pub = self.create_publisher(String, 'mission/phase', 10)
        self.create_timer(0.05, self.tick)

    def tick(self):
        if not self.enabled:
            return
        now = self.get_clock().now().nanoseconds
        if now <= 0:
            return
        if self.started_ns is None:
            self.started_ns = now
        elapsed = (now - self.started_ns) * 1e-9
        while self.index < len(self.steps) and elapsed >= self.steps[self.index][1]:
            elapsed -= self.steps[self.index][1]
            self.started_ns += int(self.steps[self.index][1] * 1e9)
            self.index += 1
        if self.index == len(self.steps):
            phase, linear, angular = 'done', 0.0, 0.0
        else:
            phase, _, linear, angular = self.steps[self.index]
        if phase != self.last_phase:
            self.get_logger().info(f'phase={phase}')
            self.last_phase = phase
        cmd = Twist(); cmd.linear.x = float(linear); cmd.angular.z = float(angular)
        self.publisher.publish(cmd)
        msg = String(); msg.data = phase; self.phase_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args); node = OpenLoopController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.publisher.publish(Twist())
        node.destroy_node(); rclpy.try_shutdown()
