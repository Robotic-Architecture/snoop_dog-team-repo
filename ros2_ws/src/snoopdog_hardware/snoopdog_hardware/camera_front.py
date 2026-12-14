"""Publish the Pi's local Picamera2 MJPEG bridge as ROS images."""
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class FrontCamera(Node):
    def __init__(self):
        super().__init__('camera_front')
        self.declare_parameter('enabled', False)
        self.declare_parameter('stream_url', 'http://127.0.0.1:8765/stream')
        self.pub = self.create_publisher(Image, 'camera/front/image_raw', qos_profile_sensor_data)
        self.latest = None; self.lock = threading.Lock(); self.stopping = False
        self.last_sent = 0
        if self.get_parameter('enabled').value:
            self.thread = threading.Thread(target=self.capture, daemon=True); self.thread.start()
            self.create_timer(.1, self.publish_frame)
        else:
            self.get_logger().info('Camera inactive')

    def capture(self):
        import cv2
        url = self.get_parameter('stream_url').value
        while not self.stopping:
            cap = cv2.VideoCapture(url)
            if not cap.isOpened():
                cap.release(); time.sleep(1.0); continue
            while not self.stopping:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.resize(frame, (320, 240))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                with self.lock:
                    self.latest = (time.monotonic(), rgb)
            cap.release()
            time.sleep(.5)

    def publish_frame(self):
        with self.lock:
            item = self.latest
        if item is None or item[0] <= self.last_sent or time.monotonic()-item[0] > .5:
            return
        self.last_sent = item[0]
        frame = item[1]
        msg = Image(); msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'snoop/camera_front_optical_frame'
        msg.height, msg.width = frame.shape[:2]; msg.encoding = 'rgb8'; msg.is_bigendian = 0
        msg.step = msg.width * 3; msg.data = frame.tobytes()
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args); node = FrontCamera()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stopping = True; node.destroy_node(); rclpy.try_shutdown()
