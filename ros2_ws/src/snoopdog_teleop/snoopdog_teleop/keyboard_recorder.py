"""Keyboard dead-man teleoperation with a timestamped, replayable command log."""
import argparse
import json
from pathlib import Path
import time
import tkinter as tk

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


MOVES = {'Up': (0.1, 0.0), 'Down': (-0.1, 0.0),
         'Left': (0.0, 0.8), 'Right': (0.0, -0.8)}


class Recorder:
    def __init__(self, path):
        self.path = path
        self.segments = []
        self.current = (0.0, 0.0)
        self.changed_at = None
        self.keys = []
        self.release_jobs = {}
        self.node = Node('keyboard_recorder')
        self.pub = self.node.create_publisher(Twist, '/snoopdog/cmd_vel/manual', 10)
        self.root = tk.Tk()
        self.root.title('SnoopDog — conduite et enregistrement')
        self.root.geometry('650x250')
        tk.Label(self.root, text='Maintiens les flèches pour conduire', font=('Sans', 17, 'bold')).pack(pady=12)
        tk.Label(self.root, text='↑ avancer   ↓ reculer   ← tourner à gauche   → tourner à droite').pack()
        tk.Label(self.root, text='Relâche pour arrêter · Entrée termine et enregistre').pack(pady=8)
        self.status = tk.StringVar(value='Au repos — clique dans cette fenêtre pour lui donner le clavier')
        tk.Label(self.root, textvariable=self.status, font=('Sans', 12)).pack(pady=10)
        self.link_status = tk.StringVar(value='Recherche de la connexion ROS…')
        tk.Label(self.root, textvariable=self.link_status).pack()
        tk.Label(self.root, text='Perte du focus : arrêt. Garde cette fenêtre active.').pack()
        self.root.bind('<KeyPress>', self.key_down)
        self.root.bind('<KeyRelease>', self.key_up)
        self.root.bind('<FocusOut>', self.focus_out)
        self.root.protocol('WM_DELETE_WINDOW', self.finish)
        self.root.after(50, self.heartbeat)

    def send(self):
        if rclpy.ok():
            msg = Twist(); msg.linear.x, msg.angular.z = self.current
            self.pub.publish(msg)

    def change(self, value):
        if value == self.current:
            return
        now = time.monotonic()
        if self.changed_at is not None:
            duration = now - self.changed_at
            if duration > 0:
                self.segments.append({'duration_s': round(duration, 6),
                                      'linear_x': self.current[0], 'angular_z': self.current[1]})
                print(f"Segment {len(self.segments)} : avance={self.current[0]:+.1f}, rotation={self.current[1]:+.1f}, durée={duration:.2f} s", flush=True)
        self.current = value
        self.changed_at = now
        self.send()
        self.status.set(f'Consigne : avance {value[0]:+.1f}, rotation {value[1]:+.1f} — {len(self.segments)} segments')

    def key_down(self, event):
        key = event.keysym
        if key == 'Return':
            self.finish(); return
        if key not in MOVES:
            return
        job = self.release_jobs.pop(key, None)
        if job is not None:
            self.root.after_cancel(job)
        if key not in self.keys:
            self.keys.append(key)
            self.change(MOVES[key])

    def key_up(self, event):
        key = event.keysym
        if key in MOVES:
            # X11 emits repeated release/press pairs while a key is held.
            old = self.release_jobs.pop(key, None)
            if old is not None:
                self.root.after_cancel(old)
            self.release_jobs[key] = self.root.after(80, lambda: self.release(key))

    def release(self, key):
        self.release_jobs.pop(key, None)
        if key in self.keys:
            self.keys.remove(key)
        self.change(MOVES[self.keys[-1]] if self.keys else (0.0, 0.0))

    def focus_out(self, _event):
        for job in self.release_jobs.values():
            self.root.after_cancel(job)
        self.release_jobs.clear(); self.keys.clear(); self.change((0.0, 0.0))

    def heartbeat(self):
        if not rclpy.ok():
            self.root.destroy()
            return
        self.send()
        self.link_status.set('Connexion ROS : OK' if self.pub.get_subscription_count() else 'Connexion ROS : aucun récepteur détecté')
        self.root.after(50, self.heartbeat)

    def finish(self):
        self.keys.clear(); self.change((0.0, 0.0)); self.send()
        if self.segments and any(s['linear_x'] or s['angular_z'] for s in self.segments):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('x', encoding='utf-8') as stream:
                json.dump({'version': 1, 'segments': self.segments}, stream, indent=2)
                stream.write('\n')
            print(f'Enregistrement : {self.path.resolve()}', flush=True)
        else:
            print('Aucun mouvement enregistré.', flush=True)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'le fichier existe déjà : {args.output}')
    rclpy.init(args=[])
    recorder = Recorder(args.output)
    try:
        recorder.root.mainloop()
    finally:
        recorder.node.destroy_node(); rclpy.try_shutdown()
