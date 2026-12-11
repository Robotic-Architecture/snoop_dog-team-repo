"""Calibration and observation assembly used by MuJoCo simulations."""
from dataclasses import dataclass
import numpy as np
from .orientation import GravityEstimator, rotation_matrix, vector3
from .telemetry import SIGNS
MASK = 0xffffffff
TICK = 5 * np.pi / (3 * 1024)

class ProtocolError(RuntimeError):
    pass


def ticks(values):
    if not isinstance(values, (tuple, list)) or len(values) != 12 or any(
            type(x) is not int or not 0 <= x <= 1023 for x in values):
        raise ProtocolError('expected 12 integer servo ticks')
    return tuple(values)


def u32(value):
    if type(value) is not int or not 0 <= value <= MASK:
        raise ProtocolError('invalid uint32')
    return value


@dataclass(frozen=True)
class Calibration:
    zero: tuple
    rotation: object
    gyro_bias: tuple = (0., 0., 0.)

    def __post_init__(self):
        object.__setattr__(self, 'zero', ticks(self.zero))
        r = rotation_matrix(self.rotation)
        r.setflags(write=False)
        object.__setattr__(self, 'rotation', r)
        object.__setattr__(self, 'gyro_bias', tuple(vector3(self.gyro_bias)))

    def positions(self, raw):
        return np.asarray(SIGNS) * (np.asarray(ticks(raw)) - self.zero) * TICK


class Observations:
    """45-dimensional vector, no invented velocities or orientation on startup."""
    def __init__(self, calibration, anchor, *, reference_ticks=None, init_max_gyro=.10):
        self.cal = calibration
        # Bench hold retains its historical anchor. Future policy inference can
        # explicitly use the same nominal reference as simulation.
        self.reference = calibration.positions(anchor if reference_ticks is None else reference_ticks)
        self.gravity = GravityEstimator(sensor_to_body=calibration.rotation,
                                        gyro_bias=calibration.gyro_bias,init_max_gyro=init_max_gyro)
        self.previous = None

    def update(self, state, previous_action, command=(0., 0., 0.)):
        q = self.cal.positions(state['p'])
        stamp = tuple((u32(state['t_us']) + x) & MASK for x in state['p_us'])
        seq, session = u32(state['seq']), u32(state['session'])
        a = np.asarray(previous_action, dtype=float)
        if a.shape != (12,) or not np.isfinite(a).all() or np.max(np.abs(a)) > 1.000001:
            raise ProtocolError('invalid previous action')
        cmd = vector3(command)
        old = self.previous
        dq = None
        if old is not None:
            old_session, old_seq, old_stamp, old_q = old
            if session != old_session or ((seq - old_seq) & MASK) != 1:
                self.gravity.reset()
            else:
                dt = np.array([(now - then) & MASK for now, then in zip(stamp, old_stamp)]) * 1e-6
                if np.all((dt >= .001) & (dt <= .15)):
                    dq = (q - old_q) / dt
                else:
                    self.gravity.reset()
        attitude = self.gravity.update_state(state)
        self.previous = (session, seq, stamp, q)
        if dq is None or attitude is None:
            return None
        obs = np.concatenate((attitude.gyro, attitude.gravity, q-self.reference, dq, a, cmd))
        if obs.shape != (45,) or not np.isfinite(obs).all():
            raise ProtocolError('invalid observation')
        return obs.astype(np.float32)


