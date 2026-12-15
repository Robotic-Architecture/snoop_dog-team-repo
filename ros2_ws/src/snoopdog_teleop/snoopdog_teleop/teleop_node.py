"""Keyboard window publishing manual velocity commands while keys are held."""
import tkinter as tk
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool


class Teleop:
    def __init__(self):
        self.node = Node('teleop_node')
        self.node.declare_parameter('linear_speed', .1)
        self.node.declare_parameter('angular_speed', .8)
        self.publisher = self.node.create_publisher(Twist, 'cmd_vel/manual', 10)
        self.camera_publisher = self.node.create_publisher(Bool, 'camera/front/enabled', 10)
        self.camera_enabled = True
        self.root = tk.Tk(); self.root.title('SnoopDog — commande du simulateur')
        self.root.geometry('570x230')
        tk.Label(self.root, text='Clique ici puis maintiens les flèches ou ZQSD', font=('Sans', 15)).pack(pady=14)
        tk.Label(self.root, text='↑ / Z : avancer     ↓ / S : reculer\n← / Q : tourner à gauche     → / D : tourner à droite').pack()
        tk.Label(self.root, text='P : couper/rétablir la caméra simulée · Espace : arrêt').pack(pady=8)
        self.status = tk.StringVar(value='Au repos')
        tk.Label(self.root, textvariable=self.status).pack()
        tk.Button(self.root, text='Arrêter', command=self.stop).pack()
        self.keys = set(); self.releases = {}; self.closed = False
        self.root.bind('<KeyPress>', self.press); self.root.bind('<KeyRelease>', self.release)
        self.root.bind('<FocusOut>', lambda _: self.stop())
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.root.after(50, self.tick)

    def press(self, event):
        key = event.keysym.lower()
        if key == 'p':
            if key not in self.keys:
                self.camera_enabled = not self.camera_enabled
                self.camera_publisher.publish(Bool(data=self.camera_enabled))
            self.keys.add(key)
            return
        if key in ('space', 'escape'):
            self.stop(); return
        job = self.releases.pop(key, None)
        if job is not None: self.root.after_cancel(job)
        self.keys.add(key)

    def release(self, event):
        key = event.keysym.lower()
        job = self.releases.pop(key, None)
        if job is not None: self.root.after_cancel(job)
        # X11 repeats release/press pairs while the key remains held.
        self.releases[key] = self.root.after(70, lambda: self.keys.discard(key))

    def send(self):
        msg = Twist()
        msg.linear.x = float(self.node.get_parameter('linear_speed').value) * (int(bool(self.keys & {'up','z','w'})) - int(bool(self.keys & {'down','s'})))
        msg.angular.z = float(self.node.get_parameter('angular_speed').value) * (int(bool(self.keys & {'left','q','a'})) - int(bool(self.keys & {'right','d'})))
        self.publisher.publish(msg)
        self.status.set(f'Avance : {msg.linear.x:+.2f} m/s · Rotation : {msg.angular.z:+.2f} rad/s')

    def stop(self):
        self.keys.clear()
        for job in self.releases.values(): self.root.after_cancel(job)
        self.releases.clear()
        if rclpy.ok(): self.send()

    def tick(self):
        if not rclpy.ok():
            self.close(); return
        rclpy.spin_once(self.node, timeout_sec=0.)
        self.send(); self.root.after(50, self.tick)

    def close(self):
        if self.closed: return
        self.closed = True; self.stop(); self.root.destroy()


def main(args=None):
    rclpy.init(args=args); app = Teleop()
    try: app.root.mainloop()
    except KeyboardInterrupt: pass
    finally:
        app.close(); app.node.destroy_node(); rclpy.try_shutdown()
