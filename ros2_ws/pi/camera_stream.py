"""Local-only CSI camera bridge, using the manufacturer's Picamera2 stack."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import signal
import time

import cv2
from picamera2 import Picamera2


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != '/stream':
            self.send_error(404); return
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.end_headers()
        try:
            while True:
                frame = camera.capture_array()[:, :, :3]
                ok, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    data = jpeg.tobytes()
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(data)).encode() + b'\r\n\r\n' + data + b'\r\n')
                time.sleep(.08)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, fmt, *args):
        pass


camera = Picamera2()
camera.configure(camera.create_video_configuration(main={'format': 'XRGB8888', 'size': (640, 480)}))
camera.start()
server = HTTPServer(('127.0.0.1', 8765), Handler)
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
try:
    server.serve_forever()
except KeyboardInterrupt:
    pass
finally:
    server.server_close()
    camera.stop()
