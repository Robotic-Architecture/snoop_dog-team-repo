"""Experimental T=702/704/705/706 serial protocol; no port is opened here."""
import json
import base64
import binascii
import math
import struct
import time

from simulation.observations import ticks
from simulation.telemetry import IDS, SIGNS


class LinkError(RuntimeError):
    pass


def decode_compact(response):
    if response.get('v') is not True:
        raise LinkError('telemetry configuration mismatch')
    try:
        payload = base64.b64decode(response['b'], validate=True)
        if len(payload) != 80 or binascii.crc_hqx(payload[:-2], 0xffff) != int.from_bytes(payload[-2:], 'little'):
            raise ValueError('invalid length or checksum')
        timestamp, imu_offset, *values = struct.unpack('<IH12H12H6f', payload[:-2])
        position, offsets, imu = values[:12], values[12:24], values[24:]
        if (any(v > 1023 for v in position) or offsets != sorted(offsets) or
                not offsets[-1] <= imu_offset <= 50000 or not all(map(math.isfinite, imu))):
            raise ValueError('invalid sensor payload')
    except (ValueError, KeyError, TypeError, struct.error, binascii.Error) as exc:
        raise LinkError('invalid compact telemetry') from exc
    return {'T': -708, 'seq': response['seq'], 't_us': timestamp, 'p': position,
            'p_us': offsets, 'imu_us': imu_offset, 'acc': imu[:3], 'gyro': imu[3:],
            'imu_ack': True, 'imu_window_valid': True}


class JointLink:
    def __init__(self, serial_port, zeros, *, timeout=.2):
        if timeout <= 0:
            raise ValueError('timeout must be positive')
        self.port = serial_port
        if self.port.timeout is None or self.port.timeout > min(timeout, .02):
            self.port.timeout = min(timeout, .02)
        self.zeros = ticks(zeros)
        self.timeout = float(timeout)
        self.token = None
        self.seq = 0
        self.sample_seq = 0
        self._buffer = bytearray()

    def request(self, command, response_type, *, seq=None, timeout=None):
        payload = (json.dumps(command, separators=(',', ':'), allow_nan=False)+'\n').encode('ascii')
        if self.port.write(payload) != len(payload):
            raise LinkError('serial short write')
        self.port.flush()
        deadline = time.monotonic()+(self.timeout if timeout is None else timeout)
        while time.monotonic() < deadline:
            if b'\n' not in self._buffer:
                self._buffer.extend(self.port.readline())
            if len(self._buffer) > 8192:
                self._buffer.clear()
                raise LinkError('serial response exceeds maximum frame length')
            if b'\n' not in self._buffer:
                continue
            line, _, remaining = self._buffer.partition(b'\n')
            self._buffer[:] = remaining
            try:
                reply = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                continue
            if not isinstance(reply, dict):
                continue
            if reply.get('T') == -706 and reply.get('reason'):
                self.token = None
                raise LinkError(f"firmware stopped session: {reply['reason']}")
            if reply.get('T') == response_type and (seq is None or reply.get('seq') == seq):
                return reply
        raise LinkError(f'timed out waiting for response {response_type}')

    def start(self, token):
        if type(token) is not int or not 1 <= token <= 0xffffffff or self.token is not None:
            raise ValueError('invalid token or session already active')
        # SSH and the remote UART relay can take longer to launch than an
        # established control-cycle round trip.
        enabled = self.request({'T': 707, 'enable': True}, -707, timeout=3.)
        if enabled.get('ok') is not True:
            raise LinkError('IMU averaging could not be enabled')
        time.sleep(.1)  # populate the 50 ms IMU window before policy inference
        try:
            state = self.request({'T': 702, 'seq': 0}, -702, seq=0)
            if (state.get('id') != IDS or state.get('sign') != SIGNS or
                    tuple(state.get('zero', ())) != self.zeros or not state.get('imu_ack') or
                    state.get('imu_window_valid') is not True):
                raise LinkError('telemetry configuration mismatch')
            ticks(state.get('p'))
            response = self.request({'T': 704, 'token': token, 'zero': self.zeros}, -704)
        except Exception:
            try:
                self.request({'T': 707, 'enable': False}, -707)
            except Exception:
                pass
            raise
        if response.get('ok') is not True or response.get('token') != token:
            self.request({'T': 707, 'enable': False}, -707)
            raise LinkError('firmware rejected joint session')
        self.token = token
        try:
            positions = ticks(response.get('p'))
        except Exception as exc:
            try:
                self.stop()
            except Exception:
                pass
            raise LinkError('invalid opening positions') from exc
        self.token, self.seq, self.sample_seq = token, 0, 0
        return positions

    def sample(self):
        if self.token is None:
            raise LinkError('no active session')
        seq = self.sample_seq
        response = self.request({'T': 708, 'seq': seq}, -708, seq=seq)
        response = decode_compact(response)
        ticks(response.get('p'))
        response['session'] = self.token
        self.sample_seq = (seq+1) & 0xffffffff
        return response

    def send_target(self, target):
        if self.token is None:
            raise LinkError('no active session')
        target = ticks(target)
        response = self.request({'T': 705, 'token': self.token, 'seq': self.seq, 'p': target},
                                -705, seq=self.seq)
        if response.get('ok') is not True:
            raise LinkError('firmware rejected target')
        self.seq = (self.seq+1) & 0xffffffff

    def stop(self):
        try:
            reply = self.request({'T': 706}, -706)
            if reply.get('ok') is not True:
                raise LinkError('stop not acknowledged')
        finally:
            self.token = None
        reply = self.request({'T': 707, 'enable': False}, -707)
        if reply.get('ok') is not True:
            raise LinkError('IMU averaging could not be disabled')
