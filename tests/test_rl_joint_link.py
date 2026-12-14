import json
import base64
import binascii
import struct
import os
import pty
import select
import subprocess
import sys
import threading
import time

import pytest
import serial

from rl_transfer.joint_link import JointLink, LinkError, decode_compact
from simulation.telemetry import IDS, SIGNS
from simulation.build_model import NOMINAL
from simulation.geometry import RADIANS_PER_TICK
from simulation.policy_runtime import ACTION_SCALE
from simulation.observations import ProtocolError
from simulation.snoop_env import SnoopEnv
from rl_transfer.controller import run
import numpy as np


class EmulatedFirmware:
    def __init__(self):
        self.timeout = .02
        self.pending = []
        self.commands = []

    def write(self, payload):
        cmd = json.loads(payload)
        self.commands.append(cmd)
        kind = cmd['T']
        if kind == 704:
            reply = {'T': -704, 'ok': True, 'token': cmd['token'], 'p': [500]*12}
        elif kind in (702, 708):
            reply = {'T': -kind, 'seq': cmd['seq'], 'p': [500]*12, 'id': IDS,
                     'sign': SIGNS, 'zero': [500]*12, 'imu_ack': True,
                     'imu_window_valid': True}
            if kind == 708:
                sample = struct.pack('<IH12H12H6f', 100, 100, *([500]*12), *([0]*12),
                                     0., 0., 9.81, 0., 0., 0.)
                sample += struct.pack('<H', binascii.crc_hqx(sample, 0xffff))
                reply = {'T': -708, 'seq': cmd['seq'], 'v': True,
                         'b': base64.b64encode(sample).decode('ascii')}
        elif kind == 705:
            reply = {'T': -705, 'ok': True, 'seq': cmd['seq']}
        elif kind == 707:
            reply = {'T': -707, 'ok': True}
        else:
            reply = {'T': -706, 'ok': True}
        self.pending.append(json.dumps(reply).encode()+b'\n')
        return len(payload)

    def flush(self):
        pass

    def readline(self):
        return self.pending.pop(0) if self.pending else b''


def test_session_has_no_implicit_motion_and_stops_explicitly():
    port = EmulatedFirmware()
    link = JointLink(port, [500]*12)
    assert link.start(123) == (500,)*12
    assert [c['T'] for c in port.commands] == [707, 702, 704]
    assert link.sample()['session'] == 123
    link.send_target([501]*12)
    link.send_target([502]*12)
    assert [c['seq'] for c in port.commands if c['T'] == 705] == [0, 1]
    link.stop()
    assert port.commands[-2:] == [{'T': 706}, {'T': 707, 'enable': False}]
    with pytest.raises(LinkError, match='no active'):
        link.send_target([500]*12)


def test_rejects_mismatched_calibration_and_invalid_targets():
    port = EmulatedFirmware()
    link = JointLink(port, [499]*12)
    with pytest.raises(LinkError, match='configuration'):
        link.start(23)
    link = JointLink(port, [500]*12)
    link.start(24)
    with pytest.raises(ProtocolError):
        link.send_target([1024]*12)
    assert not any(c['T'] == 705 for c in port.commands)
    link.stop()


def test_compact_telemetry_rejects_corruption():
    payload = struct.pack('<IH12H12H6f', 100, 100, *([500]*12), *([0]*12),
                          0., 0., 9.81, 0., 0., 0.)
    payload += struct.pack('<H', binascii.crc_hqx(payload, 0xffff))
    damaged = bytearray(payload)
    damaged[10] ^= 1
    with pytest.raises(LinkError, match='compact'):
        decode_compact({'T': -708, 'seq': 0, 'v': True,
                        'b': base64.b64encode(damaged).decode('ascii')})


def test_controller_stops_when_actor_fails():
    env = SnoopEnv(task='trot')
    env.reset(seed=42)

    class Link:
        def __init__(self):
            self.seq = 0
            self.stopped = False
            self.targets = []

        def start(self, token):
            return NOMINAL

        def sample(self):
            row = env._sample(t_us=self.seq*50000, static=True)
            row['seq'] = self.seq
            self.seq += 1
            return row

        def send_target(self, target):
            self.targets.append(target)

        def stop(self):
            self.stopped = True

    def broken_actor(_obs):
        raise RuntimeError('actor failure')

    fake = Link()
    try:
        with pytest.raises(RuntimeError, match='actor failure'):
            run(fake, broken_actor, env.calibration, 1, steps=3, log=lambda _: None,
                sleep=lambda _: None)
        assert fake.stopped
        assert fake.targets and all(np.array_equal(target, NOMINAL) for target in fake.targets)
    finally:
        env.close()


def test_controller_closes_loop_against_simulated_telemetry():
    env = SnoopEnv(task='trot', horizon=100, imu_average=True)
    env.reset(seed=42)
    env.command[:] = [.1, 0., 0.]

    class SimulatorLink:
        def __init__(self):
            self.seq = 0
            self.stopped = False

        def start(self, token):
            return NOMINAL

        def sample(self):
            row = env._sample(t_us=round(env.data.time*1e6), static=True)
            row['seq'] = self.seq
            self.seq += 1
            return row

        def send_target(self, target):
            action = np.asarray(SIGNS)*(np.asarray(target)-NOMINAL)*RADIANS_PER_TICK/ACTION_SCALE
            env.step(action)

        def stop(self):
            self.stopped = True

    fake = SimulatorLink()
    try:
        records = []
        run(fake, lambda _obs: np.zeros(12), env.calibration, 19, steps=12,
            log=records.append, clock=lambda: 0., sleep=lambda _: None)
        assert fake.stopped
        assert sum(row['ready'] for row in records) == 12
        assert env.data.time > .6
    finally:
        env.close()


def test_link_uses_real_serial_framing_via_pseudoterminal():
    master, slave = pty.openpty()
    port = serial.Serial(os.ttyname(slave), 115200, timeout=.01)
    fake = EmulatedFirmware()
    done = threading.Event()

    def firmware():
        buffer = b''
        while not done.is_set():
            try:
                data = os.read(master, 512)
            except OSError:
                return
            buffer += data
            while b'\n' in buffer:
                packet, buffer = buffer.split(b'\n', 1)
                fake.write(packet+b'\n')
                response = fake.readline()
                os.write(master, b'{"T":1001}\n'+response[:len(response)//2])
                time.sleep(.03)  # longer than a single serial read timeout
                os.write(master, response[len(response)//2:])

    worker = threading.Thread(target=firmware, daemon=True)
    worker.start()
    try:
        link = JointLink(port, [500]*12, timeout=.3)
        assert link.start(123) == (500,)*12
        assert link.sample()['seq'] == 0
        link.send_target([501]*12)
        link.stop()
    finally:
        done.set()
        port.close()
        os.close(slave)
        os.close(master)
        worker.join(timeout=1)


def test_pi_relay_forwards_both_directions_and_exits_on_eof():
    master, slave = pty.openpty()
    process = subprocess.Popen([sys.executable, '-m', 'rl_transfer.serial_bridge',
                                '--port', os.ttyname(slave)],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, bufsize=0)
    try:
        time.sleep(.15)
        process.stdin.write(b'{"T":702}\n')
        ready, _, _ = select.select([master], [], [], 2)
        assert ready and os.read(master, 1024) == b'{"T":702}\n'
        os.write(master, b'{"T":-702}\n')
        ready, _, _ = select.select([process.stdout], [], [], 2)
        assert ready and os.read(process.stdout.fileno(), 1024) == b'{"T":-702}\n'
        process.stdin.close()
        assert process.wait(timeout=2) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdout.close()
        process.stderr.close()
        os.close(slave)
        os.close(master)
