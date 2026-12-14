"""Experimental 20 Hz policy loop; accepts injected link and actor objects.

No serial port is opened here. This software has not been qualified on a
physical robot; instantiating or importing it never starts a motion.
"""
import time

import numpy as np

from simulation.build_model import NOMINAL
from simulation.geometry import RADIANS_PER_TICK
from simulation.observations import Observations
from simulation.policy_runtime import ACTION_SCALE, policy_targets
from simulation.telemetry import SIGNS


def run(link, actor, calibration, token, *, steps, log, clock=time.monotonic, sleep=time.sleep):
    if type(steps) is not int or steps < 1:
        raise ValueError('steps must be positive')
    started = False
    primary_error = None
    try:
        anchor = np.asarray(link.start(token))
        started = True
        previous = np.asarray(SIGNS)*(anchor-np.asarray(NOMINAL))*RADIANS_PER_TICK/ACTION_SCALE
        if not np.isfinite(previous).all() or np.max(np.abs(previous)) > 1:
            raise ValueError('measured startup pose lies outside policy action range')
        builder = Observations(calibration, NOMINAL, reference_ticks=NOMINAL)
        command = (.1, 0., 0.)
        phase = yaw = 0.
        previous_stamp = None
        active = 0
        for sample_index in range(steps+100):
            start = clock()
            state = link.sample()
            observation = builder.update(state, previous, command)
            stamp = (int(state['t_us'])+int(state['imu_us'])) & 0xffffffff
            dt = None if previous_stamp is None else ((stamp-previous_stamp) & 0xffffffff)*1e-6
            previous_stamp = stamp
            if dt is not None and not .025 <= dt <= .075:
                raise ValueError('observation interval outside expected 20 Hz range')
            if observation is None or dt is None:
                target = tuple(int(v) for v in anchor)
                ready = False
                action = None
            else:
                yaw += -float(np.dot(observation[:3], observation[3:6]))*dt
                policy_obs = np.r_[observation, np.sin(2*np.pi*phase), np.cos(2*np.pi*phase),
                                   np.sin(yaw), np.cos(yaw)].astype(np.float32)
                action = np.asarray(actor(policy_obs), dtype=float)
                target, previous = policy_targets(policy_obs, action, list(calibration.zero))
                ready = True
            link.send_target(list(target))
            elapsed = clock()-start
            log({'sample': sample_index, 'ready': ready, 'target': list(target), 'cycle_s': elapsed,
                 'state': state, 'action': None if action is None else action.tolist()})
            if elapsed > .06:
                raise TimeoutError('20 Hz control cycle exceeded 60 ms')
            if ready:
                active += 1
                phase = (phase+.05/.4)%1.
                if active >= steps:
                    return
            sleep(max(0., .05-elapsed))
        raise TimeoutError('observation estimator did not initialize')
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        if started:
            try:
                link.stop()
            except Exception as stop_error:
                if primary_error is None:
                    raise
                if hasattr(primary_error, 'add_note'):
                    primary_error.add_note(f'stop request failed: {stop_error}')
