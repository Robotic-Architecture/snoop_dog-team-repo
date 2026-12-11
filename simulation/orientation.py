"""Experimental gravity estimator. No serial I/O, no motor commands.
Input: accelerometer specific force (m/s²), gyro (rad/s), ESP32 uint32 us.
Output: unit gravity vector in body frame, or None while not initialized.
"""
from dataclasses import dataclass
import math
import numpy as np

G = 9.80665
MASK = 0xffffffff


def vector3(value):
    a = np.asarray(value, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError('expected three finite values')
    return a


def rotation_matrix(value):
    r = np.asarray(value, dtype=float)
    if (r.shape != (3, 3) or not np.isfinite(r).all()
            or not np.allclose(r @ r.T, np.eye(3), atol=1e-7, rtol=0)
            or not np.isclose(np.linalg.det(r), 1., atol=1e-7, rtol=0)):
        raise ValueError('sensor_to_body must be a proper rotation')
    return r.copy()


def uint32(value):
    if type(value) is not int or not 0 <= value <= MASK:
        raise ValueError('expected uint32')
    return value


def propagate_gravity(g, gyro, dt):
    # g_body = R_world_body.T @ g_world; g_dot = -omega_body x g_body.
    v = -gyro * dt
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return g.copy()
    u = v / angle
    return (g * math.cos(angle) + np.cross(u, g) * math.sin(angle)
            + u * np.dot(u, g) * (1 - math.cos(angle)))


@dataclass(frozen=True)
class Orientation:
    gravity: tuple
    gyro: tuple
    acceleration: tuple
    timestamp_us: int
    accel_corrected: bool


class GravityEstimator:
    def __init__(self, *, sensor_to_body, gyro_bias=(0., 0., 0.),
                 tau_s=.5, max_gap_s=.15, init_samples=5, init_max_gyro=.10):
        self.rotation = rotation_matrix(sensor_to_body)
        self.bias = vector3(gyro_bias).copy()  # bias in sensor coordinates
        if (not math.isfinite(tau_s) or tau_s <= 0 or
                not math.isfinite(max_gap_s) or not 0 < max_gap_s <= 1 or
                type(init_samples) is not int or init_samples < 2 or
                not math.isfinite(init_max_gyro) or not 0 < init_max_gyro < 1.):
            raise ValueError('invalid filter configuration')
        self.tau = tau_s
        self.max_gap = max_gap_s
        self.init_samples = init_samples
        self.init_max_gyro = init_max_gyro
        self.reset()

    def reset(self):
        self._gravity = None
        self._timestamp = None
        self._previous_gyro = None
        self._initial = []
        self._session = None

    def update(self, *, t_us, acc, gyro):
        try:
            t = uint32(t_us)
            a_sensor, w_sensor = vector3(acc), vector3(gyro)
            # Values at/above the configured gyro range are not reliable.
            if np.max(np.abs(w_sensor)) >= math.radians(499):
                raise ValueError('gyro near saturation')
            a = self.rotation @ a_sensor
            w = self.rotation @ (w_sensor - self.bias)
        except (ValueError, TypeError, OverflowError):
            self.reset()
            raise
        dt = None if self._timestamp is None else ((t-self._timestamp)&MASK)*1e-6
        if dt is not None and (dt <= 0 or dt > self.max_gap):
            self._gravity = None
            self._initial.clear()
            self._previous_gyro = None
            dt = None
        self._timestamp = t
        norm = float(np.linalg.norm(a))
        # Magnitude gate is heuristic, not a proof of absence of translation.
        trusted = (abs(norm-G) <= .15*G and
                   np.max(np.abs(a_sensor)) < 1.95*G)
        accel_gravity = -a / norm if trusted else None
        if self._gravity is None:
            stationary = trusted and np.linalg.norm(w) < self.init_max_gyro
            if not stationary:
                self._initial.clear()
            else:
                if self._initial and np.dot(accel_gravity, self._initial[0]) < math.cos(math.radians(5)):
                    self._initial.clear()
                self._initial.append(accel_gravity)
                if len(self._initial) >= self.init_samples:
                    g = np.mean(self._initial, axis=0)
                    self._gravity = g / np.linalg.norm(g)
                    self._initial.clear()
            self._previous_gyro = w
            if self._gravity is None:
                return None
            corrected = True
        else:
            g = propagate_gravity(self._gravity, (w+self._previous_gyro)*.5, dt)
            # Reject large innovations instead of snapping toward a shock.
            corrected = bool(trusted and np.dot(g, accel_gravity) > math.cos(math.radians(30)))
            if corrected:
                k = -math.expm1(-dt/self.tau)
                g = (1-k)*g + k*accel_gravity
            self._gravity = g / np.linalg.norm(g)
            self._previous_gyro = w
        return Orientation(tuple(map(float, self._gravity)), tuple(map(float, w)),
                           tuple(map(float, a)), t, corrected)

    def update_state(self, state):
        """Accept decoded SnoopLink STATE or diagnostic telemetry dict.
        Caller must supply fresh, ordered samples from a single live stream.
        """
        try:
            session = state.get('session')
            if session is not None:
                uint32(session)
            if session != self._session:
                self.reset()
                self._session = session
            t = uint32(state['t_us'])
            offset = uint32(state['imu_us'])
            if offset > 50000:
                raise ValueError('IMU offset too large')
            return self.update(t_us=(t+offset)&MASK, acc=state['acc'], gyro=state['gyro'])
        except (KeyError, ValueError, TypeError, OverflowError):
            self.reset()
            raise
