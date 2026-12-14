"""Display the Pi's annotated red-line image without sending commands."""
import tkinter as tk

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from PIL import Image as PILImage, ImageTk


class Viewer:
    def __init__(self):
        self.node = Node('line_viewer')
        self.root = tk.Tk(); self.root.title('SnoopDog — aperçu de la ligne')
        self.label = tk.Label(self.root, text='En attente des images de la caméra…'); self.label.pack()
        self.status = tk.StringVar(value='En attente de la détection…')
        tk.Label(self.root, textvariable=self.status).pack()
        tk.Label(self.root, text='Vert : position souhaitée à gauche · Rouge : ligne détectée').pack()
        self.node.create_subscription(Image, '/snoopdog/perception/red_line_debug', self.image, qos_profile_sensor_data)
        self.node.create_subscription(String, '/snoopdog/perception/red_line_status', lambda msg:self.status.set(msg.data), 10)
        self.root.after(30, self.spin)
        self.root.protocol('WM_DELETE_WINDOW', self.root.destroy)
        self.photo = None

    def image(self, msg):
        if msg.encoding != 'rgb8' or msg.step != msg.width*3 or len(msg.data) != msg.height*msg.step:
            return
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height,msg.width,3))
        self.photo = ImageTk.PhotoImage(PILImage.fromarray(arr).resize((640,480)))
        self.label.configure(image=self.photo, text='')

    def spin(self):
        if not rclpy.ok(): self.root.destroy(); return
        rclpy.spin_once(self.node, timeout_sec=0)
        self.root.after(30, self.spin)


def main():
    rclpy.init(); viewer = Viewer()
    try:
        viewer.root.mainloop()
    finally:
        viewer.node.destroy_node(); rclpy.try_shutdown()
