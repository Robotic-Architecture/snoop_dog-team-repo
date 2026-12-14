"""Pure simulation-to-hardware policy arithmetic; this module never opens UART.

The returned servo targets are *hypothetical*. They must not be sent to a robot:
the existing firmware guard is bench-only and the dynamic workspace, IMU
averaging and hardware timing have not yet been validated.
"""
from dataclasses import dataclass
import math
import numpy as np

from simulation.geometry import RADIANS_PER_TICK
from simulation.telemetry import SIGNS
from simulation.build_model import NOMINAL, WIGGLE, SERVO_NO_LOAD_RAD_S
from simulation.stock_gait import footspace_targets

ACTION_SCALE=np.array([.35 if i in WIGGLE else .6 for i in range(12)])
CONTROL_PERIOD=.05
RESIDUAL_SCALE=.35


def policy_targets(observation, actor_action, calibration_zero):
    """Reproduce the v3 simulation action path without any hardware access.

    ``observation`` must contain the 49 values seen by the policy including
    current command, gait phase and integrated relative heading. Output is a
    12-tick target in firmware servo order, and normalized applied targets.
    """
    obs=np.asarray(observation,dtype=float)
    action=np.asarray(actor_action,dtype=float)
    if obs.shape!=(49,) or action.shape!=(12,) or not np.isfinite(obs).all() or not np.isfinite(action).all():
        raise ValueError('expected finite policy observation (49) and action (12)')
    if len(calibration_zero)!=12 or any(type(v) is not int or not 0<=v<=1023 for v in calibration_zero):
        raise ValueError('expected 12 calibrated zero ticks')
    phase_pair=obs[45:47];heading_pair=obs[47:49]
    if not np.isclose(np.linalg.norm(phase_pair),1.,atol=1e-4) or not np.isclose(np.linalg.norm(heading_pair),1.,atol=1e-4):
        raise ValueError('invalid phase or heading representation')
    phase=(math.atan2(phase_pair[0],phase_pair[1])/(2*math.pi))%1.
    vx,vy,yaw=obs[42:45]
    # The simulation advances desired heading by one control period before
    # evaluating the reference, so account for commanded yaw during the step.
    heading_error=math.atan2(heading_pair[0],heading_pair[1])-yaw*CONTROL_PERIOD
    yaw_reference=yaw+float(np.clip(-.5*heading_error,-.15,.15))*min(abs(vy)/.03,1.)
    ticks=np.asarray(footspace_targets(phase,vx,vy,yaw_reference,calibration_zero))
    reference=np.asarray(SIGNS)*(ticks-np.asarray(NOMINAL))*RADIANS_PER_TICK/ACTION_SCALE
    requested=np.rint(np.clip(reference+RESIDUAL_SCALE*np.clip(action,-1.,1.),-1.,1.)*ACTION_SCALE/RADIANS_PER_TICK).astype(int)
    previous=np.rint(obs[30:42]*ACTION_SCALE/RADIANS_PER_TICK).astype(int)
    max_step=int(np.floor(SERVO_NO_LOAD_RAD_S*CONTROL_PERIOD/RADIANS_PER_TICK))
    limits=np.floor(ACTION_SCALE/RADIANS_PER_TICK).astype(int)
    applied=np.clip(np.clip(requested,previous-max_step,previous+max_step),-limits,limits)
    servo=np.asarray(NOMINAL)+np.asarray(SIGNS)*applied
    if np.any(servo<0) or np.any(servo>1023):raise ValueError('hypothetical servo target outside protocol range')
    return tuple(int(x) for x in servo),applied*RADIANS_PER_TICK/ACTION_SCALE


def constrained_policy_targets(observation, actor_action, calibration_zero, last, *, max_step_ticks=20):
    """Match the optional simulation slew and planar projection, without I/O."""
    from simulation.planar_workspace import project_path
    last=np.asarray(last)
    if (last.shape!=(12,) or not np.issubdtype(last.dtype,np.integer) or
            np.any(last<0) or np.any(last>1023) or type(max_step_ticks) is not int or max_step_ticks<1):
        raise ValueError('invalid last target or slew')
    obs=np.asarray(observation,dtype=float)
    expected=np.asarray(NOMINAL)+np.asarray(SIGNS)*np.rint(obs[30:42]*ACTION_SCALE/RADIANS_PER_TICK).astype(int)
    if not np.array_equal(last,expected):
        raise ValueError('previous action does not match last target')
    target,_=policy_targets(obs,actor_action,calibration_zero)
    limited=np.clip(np.asarray(target),last-max_step_ticks,last+max_step_ticks).astype(int)
    projected,clipped=project_path(last,limited,np.asarray(calibration_zero))
    normalized=np.asarray(SIGNS)*(np.asarray(projected)-np.asarray(NOMINAL))*RADIANS_PER_TICK/ACTION_SCALE
    return projected,normalized,clipped


@dataclass(frozen=True)
class BenchGuardResult:
    accepted: bool
    max_from_anchor: int
    max_from_last: int
    reason: str


def check_existing_bench_guard(target, anchor, last, *, radius=12, step=2):
    """Mirror the existing numerical JointGuard envelope without sending data.

    Session, watchdog, minimum interval, battery and physical geometry are
    deliberately not evaluated, so numerical acceptance is not permission to
    actuate. This never changes firmware limits.
    """
    vectors=[]
    for value in (target,anchor,last):
        a=np.asarray(value)
        if a.shape!=(12,) or not np.issubdtype(a.dtype,np.integer) or np.any(a<0) or np.any(a>1023):
            raise ValueError('expected 12 integer servo ticks in range')
        vectors.append(a.astype(int))
    target,anchor,last=vectors
    da=int(np.max(np.abs(target-anchor)));dl=int(np.max(np.abs(target-last)))
    reason='anchor_radius' if da>radius else 'step_limit' if dl>step else 'numerical_limits_only'
    return BenchGuardResult(da<=radius and dl<=step,da,dl,reason)
