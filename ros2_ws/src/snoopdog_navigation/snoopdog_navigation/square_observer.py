"""Simulation-only visualization and measurement; publishes no command."""
import json
import math
from pathlib import Path as FilePath

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import String


def yaw(pose):
    q = pose.orientation
    return math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))


def wrap(x):
    return math.atan2(math.sin(x), math.cos(x))


class SquareObserver(Node):
    def __init__(self):
        super().__init__('square_observer')
        self.declare_parameter('side_length', 1.56)
        self.declare_parameter('side_width', 0.98)
        self.declare_parameter('report_path', '')
        self.length = float(self.get_parameter('side_length').value)
        self.width = float(self.get_parameter('side_width').value)
        self.report_path = self.get_parameter('report_path').value
        self.actual = Path(); self.actual.header.frame_id = 'snoop/odom'
        self.reference = None; self.latest = None; self.phase = None; self.boundaries = {}; self.side_tracks = {}
        self.finished = False; self.last_sample_ns = -1
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.actual_pub = self.create_publisher(Path, 'mission/actual_path', qos)
        self.ref_pub = self.create_publisher(Path, 'mission/reference_path', qos)
        self.create_subscription(Odometry, '/model/snoop/odometry', self.odometry, 10)
        self.create_subscription(String, 'mission/phase', self.on_phase, 10)

    def odometry(self, msg):
        pose = PoseStamped(); pose.header = msg.header; pose.pose = msg.pose.pose
        self.latest = pose
        now = msg.header.stamp.sec * 1000000000 + msg.header.stamp.nanosec
        if self.phase is not None and not self.finished and (self.last_sample_ns < 0 or now - self.last_sample_ns >= 100000000):
            self.last_sample_ns = now
            self.actual.header = msg.header
            self.actual.poses.append(pose)
            if self.phase.startswith('side_'):
                self.side_tracks.setdefault(self.phase, []).append((pose.pose.position.x, pose.pose.position.y))
            self.actual_pub.publish(self.actual)
            if self.reference:
                self.ref_pub.publish(self.reference)

    def on_phase(self, msg):
        if self.latest is None or self.finished:
            return
        if msg.data != self.phase:
            self.phase = msg.data
            p = self.latest.pose
            self.boundaries[msg.data] = (p.position.x, p.position.y, yaw(p))
            if msg.data == 'side_1':
                self.reference = self.make_reference(self.latest)
            if msg.data == 'done':
                self.finish()

    def make_reference(self, start):
        result = Path(); result.header = start.header
        theta = yaw(start.pose); x = start.pose.position.x; y = start.pose.position.y
        for dx, dy in ((0,0), (1,0), (1,1), (0,1), (0,0)):
            p = PoseStamped(); p.header = start.header
            p.pose.position.x = x + dx*self.length*math.cos(theta) - dy*self.width*math.sin(theta)
            p.pose.position.y = y + dx*self.length*math.sin(theta) + dy*self.width*math.cos(theta)
            p.pose.position.z = start.pose.position.z
            p.pose.orientation.w = 1.0; result.poses.append(p)
        return result

    def finish(self):
        self.finished = True
        def dist(a,b): return math.hypot(a[0]-b[0], a[1]-b[1])
        try:
            sides = [dist(self.boundaries[f'side_{i}'], self.boundaries[f'settle_side_{i}']) for i in range(1,5)]
            travelled = [sum(dist(a,b) for a,b in zip(self.side_tracks.get(f'side_{i}', []), self.side_tracks.get(f'side_{i}', [])[1:])) for i in range(1,5)]
            deviation = []
            for i in range(1, 5):
                a = self.boundaries[f'side_{i}']; b = self.boundaries[f'settle_side_{i}']
                dx, dy = b[0]-a[0], b[1]-a[1]
                deviation.append(max((abs(dx*(p[1]-a[1])-dy*(p[0]-a[0]))/max(1e-12, math.hypot(dx,dy)) for p in self.side_tracks.get(f'side_{i}', [])), default=0.0))
            angles = [math.degrees(wrap(self.boundaries[f'settle_turn_{i}'][2] - self.boundaries[f'turn_{i}'][2])) for i in range(1,5)]
            settled_angles = [math.degrees(wrap(self.boundaries[f'side_{i+1}' if i < 4 else 'done'][2] - self.boundaries[f'turn_{i}'][2])) for i in range(1,5)]
            start, end = self.boundaries['side_1'], self.boundaries['done']
            report = {'side_distances_m': sides, 'side_path_length_m': travelled, 'side_max_cross_track_m': deviation,
                      'turn_angles_deg': angles, 'turn_angles_after_settle_deg': settled_angles,
                      'closure_error_m': dist(start,end),
                      'final_heading_error_deg': math.degrees(wrap(end[2]-start[2])),
                      'boundaries': self.boundaries}
        except KeyError as exc:
            report = {'error': f'missing phase {exc}', 'boundaries': self.boundaries}
        text = json.dumps(report, indent=2)
        self.get_logger().info('Evaluation (never used by controller):\n' + text)
        if self.report_path:
            FilePath(self.report_path).write_text(text + '\n')


def main(args=None):
    rclpy.init(args=args); node = SquareObserver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node(); rclpy.try_shutdown()
