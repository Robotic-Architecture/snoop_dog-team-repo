"""Expose an SSH byte relay as a serial-like stream without shell expansion."""
import os
import re
import select
import subprocess
import time


class SshSerial:
    def __init__(self, host):
        if not re.fullmatch(r'[A-Za-z0-9._-]+', host):
            raise ValueError('invalid Pi host')
        # The two remote paths are fixed and installed separately; `host` is
        # constrained above because SSH assembles its remote command in a shell.
        self.process = subprocess.Popen([
            'ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=3',
            '-o', 'ServerAliveInterval=2', '-o', 'ServerAliveCountMax=2',
            f'ws@{host}', '/home/ws/wavego_pro/ugv_rpi/ugv-env/bin/python',
            '/home/ws/snoopdog-ros2/pi/rl_serial_bridge.py'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self.timeout = .02
        self._buffer = bytearray()

    def write(self, data):
        return os.write(self.process.stdin.fileno(), data)

    def flush(self):
        pass  # os.write sends directly to the SSH pipe

    def readline(self):
        deadline = time.monotonic()+self.timeout
        while b'\n' not in self._buffer:
            wait = deadline-time.monotonic()
            if wait <= 0:
                break
            ready, _, _ = select.select([self.process.stdout.fileno()], [], [], wait)
            if not ready:
                break
            chunk = os.read(self.process.stdout.fileno(), 4096)
            if not chunk:
                raise OSError('SSH serial bridge closed')
            self._buffer.extend(chunk)
        if b'\n' in self._buffer:
            line, _, remaining = self._buffer.partition(b'\n')
            self._buffer[:] = remaining
            return bytes(line)+b'\n'
        partial = bytes(self._buffer)
        self._buffer.clear()
        return partial

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()
