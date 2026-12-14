"""Visual line following with separate forward, alignment and corner actions."""
import time
import math

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from std_msgs.msg import String
from rcl_interfaces.msg import SetParametersResult
from snoopdog_perception.red_line import detect_red_line


class Steering:
    """Image-space steering for discrete stock gaits; no diagonal movement."""
    def __init__(self, target=.22, deadband=.06, correction_duration=.18, correction_interval=1.0, search_timeout=15.0):
        self.target = target
        self.deadband = deadband; self.correction_duration = correction_duration
        self.correction_interval = correction_interval
        self.search_timeout = search_timeout
        self.near = None; self.far = None
        self.corner_candidate = 0; self.corner_count = 0
        self.tracked = False; self.visible_count = 0
        self.searching = False; self.search_started = 0.0; self.search_failed = False
        self.current_corner = 0
        self.turn_direction = 0; self.pulse_until = 0.0; self.next_correction = 0.0

    def observe(self, line):
        if line is None:
            self.visible_count = 0
            self.corner_candidate = self.corner_count = 0
            return
        self.visible_count += 1
        if self.visible_count >= 3:
            self.tracked = True
        weight = .55 if self.searching else .2
        self.near = line.near_x if self.near is None else (1-weight)*self.near + weight*line.near_x
        self.far = line.far_x if self.far is None else (1-weight)*self.far + weight*line.far_x
        corner = line.corner_direction
        if corner and corner == self.corner_candidate:
            self.corner_count += 1
        elif corner:
            self.corner_candidate = corner; self.corner_count = 1
        else:
            self.corner_candidate = 0; self.corner_count = 0
        self.current_corner = corner

    def command(self, now, line_available=True, camera_fresh=True):
        if not camera_fresh:
            return 0.0, 0.0, 'caméra périmée ; arrêt'
        if self.search_failed:
            if line_available and self.visible_count >= 2:
                self.search_failed = False; self.searching = False
                self.next_correction = now + .5
                return .1, 0.0, 'ligne retrouvée après arrêt ; avance'
            return 0.0, 0.0, 'ligne introuvable ; arrêt'
        if not self.searching and ((not line_available and self.tracked) or
                                   (line_available and self.corner_count >= 3 and self.corner_candidate < 0)):
            self.searching = True; self.search_started = now
            self.turn_direction = 0; self.visible_count = 0
            self.near = self.far = None
        if self.searching:
            elapsed = now - self.search_started
            if elapsed > self.search_timeout:
                self.search_failed = True
                return 0.0, 0.0, 'ligne introuvable après virage ; arrêt'
            if (elapsed >= .6 and line_available and self.visible_count >= 2 and
                    not self.current_corner and self.near is not None and self.far is not None):
                expected_far = .5 + .36 * (self.near - .5)
                # The next side can first appear on the right of the image.
                # Accept it there, then align instead of completing a full turn.
                if .02 <= self.near <= .98 and abs(self.far - expected_far) < .20:
                    self.searching = False
                    self.corner_candidate = self.corner_count = 0
                    self.next_correction = now
            if self.searching:
                return 0.0, .8, 'virage à gauche ; recherche ligne'
        if not line_available or self.near is None or self.far is None:
            return 0.0, 0.0, 'ligne non détectée ; arrêt'
        # Parallel floor lines converge toward the image vanishing point; using
        # far_x-near_x directly would mistake perspective for body yaw.
        expected_far = .5 + .36 * (self.near - .5)
        heading_error = self.far - expected_far
        lateral_error = self.near - self.target
        # Position must remain decisive after a corner: otherwise a line in
        # the middle can cancel a heading term and be incorrectly considered aligned.
        error = .75 * lateral_error + .25 * heading_error
        # Firmware has only full-speed discrete directions: small, spaced
        # pivots reduce correction strength without pretending to set speed.
        if self.turn_direction and now < self.pulse_until:
            return 0.0, self.turn_direction*.8, f'correction err={error:+.3f}'
        self.turn_direction = 0
        if abs(error) > self.deadband and now >= self.next_correction:
            self.turn_direction = -1 if error > 0 else 1
            self.pulse_until = now + self.correction_duration
            self.next_correction = now + self.correction_interval
        if self.turn_direction:
            return 0.0, self.turn_direction*.8, f'correction err={error:+.3f}'
        return .1, 0.0, f'tout droit err={error:+.3f}'


class LineFollower(Node):
    def __init__(self):
        super().__init__('line_follower')
        self.declare_parameter('motion_enabled', False)
        self.declare_parameter('target_x', .22)
        self.declare_parameter('correction_deadband', .06)
        self.declare_parameter('correction_duration', .18)
        self.declare_parameter('correction_interval', 1.0)
        self.declare_parameter('missing_tolerance', .90)
        self.declare_parameter('search_timeout', 15.0)
        self.target = float(self.get_parameter('target_x').value)
        if not 0 < self.target < .5:
            raise ValueError('target_x must be on the left of the image')
        self.motion = self.get_parameter('motion_enabled').value
        deadband = float(self.get_parameter('correction_deadband').value)
        duration = float(self.get_parameter('correction_duration').value)
        interval = float(self.get_parameter('correction_interval').value)
        self.missing_tolerance = float(self.get_parameter('missing_tolerance').value)
        search_timeout = float(self.get_parameter('search_timeout').value)
        if not (0 < deadband < 1 and 0 < duration <= interval and 0 < self.missing_tolerance <= 2 and 0 < search_timeout <= 60):
            raise ValueError('invalid correction parameters')
        self.steering = Steering(self.target, deadband, duration, interval, search_timeout)
        self.add_on_set_parameters_callback(self.on_tuning_parameters)
        self.last_frame = 0.0; self.last_detection = 0.0; self.last_valid = None
        self.command = self.create_publisher(Twist, 'cmd_vel/nav', 10)
        self.debug = self.create_publisher(Image, 'perception/red_line_debug', qos_profile_sensor_data)
        self.status = self.create_publisher(String, 'perception/red_line_status', 10)
        self.create_subscription(Image, 'camera/front/image_raw', self.image, qos_profile_sensor_data)
        self.create_timer(.1, self.tick)

    def on_tuning_parameters(self, changes):
        names = ('target_x', 'correction_deadband', 'correction_duration',
                 'correction_interval', 'missing_tolerance', 'search_timeout')
        values = {name: float(self.get_parameter(name).value) for name in names}
        try:
            for param in changes:
                if param.name in values:
                    values[param.name] = float(param.value)
            if not all(math.isfinite(v) for v in values.values()):
                raise ValueError('parameters must be finite')
            if not (0 < values['target_x'] < .5 and 0 < values['correction_deadband'] < 1 and
                    0 < values['correction_duration'] <= values['correction_interval'] and
                    0 < values['missing_tolerance'] <= 2 and 0 < values['search_timeout'] <= 60):
                raise ValueError('invalid line following parameters')
        except (ValueError, TypeError) as exc:
            return SetParametersResult(successful=False, reason=str(exc))
        self.target = self.steering.target = values['target_x']
        self.steering.deadband = values['correction_deadband']
        self.steering.correction_duration = values['correction_duration']
        self.steering.correction_interval = values['correction_interval']
        self.steering.search_timeout = values['search_timeout']
        self.missing_tolerance = values['missing_tolerance']
        return SetParametersResult(successful=True)

    def image(self, msg):
        if msg.encoding != 'rgb8' or msg.step != msg.width*3 or len(msg.data) != msg.height*msg.step:
            return
        frame = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height,msg.width,3)).copy()
        prior = self.steering.near if self.last_detection and time.monotonic()-self.last_detection < 1.5 else None
        line, _ = detect_red_line(frame, min_pixels=max(30, int(msg.width*msg.height*.0003)), expected_x=prior)
        self.last_frame = time.monotonic()
        if line is not None:
            self.last_valid = line; self.last_detection = self.last_frame
            self.steering.observe(line)
        else:
            self.steering.observe(None)
        x = int(self.target*msg.width)
        cv2.line(frame, (x, 0), (x, msg.height-1), (0,255,0), 2)
        label = 'LINE LOST'
        if line is not None:
            near = (int(line.near_x*msg.width), int(msg.height*.84))
            far = (int(line.far_x*msg.width), int(msg.height*.62))
            cv2.line(frame, near, far, (255,0,0), 3)
            label = f'near={line.near_x:.2f} far={line.far_x:.2f} corner={line.corner_direction:+d}'
        cv2.putText(frame, label, (5,20), cv2.FONT_HERSHEY_SIMPLEX, .42, (255,255,255), 1)
        out = Image(); out.header = msg.header; out.height = msg.height; out.width = msg.width
        out.encoding = 'rgb8'; out.is_bigendian = 0; out.step = msg.width*3; out.data = frame.tobytes()
        self.debug.publish(out)

    def tick(self):
        now = time.monotonic()
        cmd = Twist(); camera_fresh = now-self.last_frame < .5
        available = self.last_valid is not None and now-self.last_detection < self.missing_tolerance
        status = String()
        x, z, detail = self.steering.command(now, line_available=available, camera_fresh=camera_fresh)
        if self.last_valid is not None and available:
            line = self.last_valid
            geometry = f'proche={line.near_x:.3f}; loin={line.far_x:.3f}; angle={line.corner_direction:+d}'
        else:
            geometry = 'ligne=absente'
        status.data = f'{detail}; {geometry}; cible={self.target:.2f}; motion={self.motion}'
        if self.motion:
            cmd.linear.x, cmd.angular.z = x, z
        self.status.publish(status); self.command.publish(cmd)


def main(args=None):
    rclpy.init(args=args); node = LineFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok(): node.command.publish(Twist())
        node.destroy_node(); rclpy.try_shutdown()
