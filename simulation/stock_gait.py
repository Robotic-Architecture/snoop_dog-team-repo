"""Offline reproduction of default stock simple gait and joint targets.

This checks mathematical reachability only. It does not establish physical
clearance, motor strength, stability or safe motion on the robot.
"""
import math
from simulation.geometry import BACK, FORE, RADIANS_PER_TICK
from simulation.telemetry import SIGNS
from simulation.build_model import WIGGLE
from simulation.kinematics import planar_inverse


def foot(cycle, direction, x_offset, z_offset):
    # Default simpleGait passes statusInput=1 (also for turns, because the
    # firmware parameter is uint8_t and the call site's 1.5 is truncated).
    phase = cycle if cycle <= 1 else cycle-1
    lift, height, span, acceleration, fraction = .009, .095, .040, .005, .25
    support = 1-fraction
    transition = acceleration/(2*acceleration+span)*support
    if phase < support:
        if phase <= transition:
            down = height-lift + phase/transition*lift
        elif phase <= support-transition:
            down = height
        else:
            down = height-(phase-(support-transition))/transition*lift
        distance = span/2+acceleration-phase/support*(span+2*acceleration)
    else:
        down=height-lift
        distance=-(span/2+acceleration)+(phase-support)/fraction*(span+2*acceleration)
    angle=math.radians(direction)
    return x_offset+math.cos(angle)*distance, down, z_offset+math.sin(angle)*distance


def targets(phase, forward, turn, zero):
    if not 0 <= phase <= 1 or (forward,turn) == (0,0):
        raise ValueError('invalid phase or stationary command')
    if forward not in (-1,0,1) or turn not in (-1,0,1) or len(zero)!=12:
        raise ValueError('invalid gait command or calibration')
    commands = {(1,0):(0,0),(-1,0):(180,0),(1,-1):(30,0),(1,1):(-30,0),
                (-1,1):(-120,0),(-1,-1):(120,0),(0,-1):(0,-1),(0,1):(0,1)}
    direction, spin=commands[(forward,turn)]
    return directional_targets(phase,direction,spin,zero)


def directional_targets(phase, direction, spin, zero):
    """Stock foot trajectory for a continuous direction or a pure spin."""
    if not 0 <= phase <= 1 or spin not in (-1,0,1) or len(zero)!=12:
        raise ValueError('invalid gait direction')
    out=[None]*12
    for leg in range(4):
        group=phase if leg in (0,3) else phase+.5
        if spin:
            theta=(90 if spin==-1 else -90)*(1 if leg in (0,3) else -1)
        else:
            theta=direction*(1 if leg in (0,1) else -1)
        x,y,z=foot(group,theta,.016 if leg in (0,2) else -.016,.025)
        radius=math.hypot(y,z)
        if radius <= .01915: raise ValueError('unreachable wiggle plane')
        wave=math.acos(.01915/radius)+math.atan(z/y)-math.pi/2
        fore,back=planar_inverse(x,math.sqrt(radius*radius-.01915**2))
        for index,angle in ((FORE[leg],fore),(BACK[leg],back),(WIGGLE[leg],wave)):
            raw=zero[index]+SIGNS[index]*angle/RADIANS_PER_TICK
            if not 0 <= raw <= 1023: raise ValueError(f'joint {index} out of range')
            out[index]=math.floor(raw+.5)
    return tuple(out)


def footspace_targets(phase, vx, vy, yaw, zero):
    """Provisional continuous commanded gait, scaled in foot space.

    Positions are the stock IK coordinates. This is purely a simulation
    reference, and its amplitude/turn calibration is not measured hardware.
    """
    if not 0 <= phase <= 1 or len(zero)!=12 or not all(math.isfinite(v) for v in (vx,vy,yaw)):
        raise ValueError('invalid footspace command')
    speed=math.hypot(vx,vy)
    translate=min(speed/.1,1.)
    spin=.25*min(abs(yaw)/.25,1.)
    normalizer=max(1.,translate+spin)
    # Preserve swing clearance for slow, non-zero commands; ease it to zero
    # only near a full stop. Horizontal stride still follows commanded speed.
    lift_scale=min(1.,max(speed/.03,abs(yaw)/.1))
    direction=math.degrees(math.atan2(vy,vx)) if speed>1e-12 else 0.
    out=[None]*12
    for leg in range(4):
        group=phase if leg in (0,3) else phase+.5
        x0=.016 if leg in (0,2) else -.016
        theta=direction*(1 if leg in (0,1) else -1)
        tx,down,tz=foot(group,theta,x0,.025)
        spin_sign=-1 if yaw>0 else 1
        spin_theta=(90 if spin_sign==-1 else -90)*(1 if leg in (0,3) else -1)
        sx,_,sz=foot(group,spin_theta,x0,.025)
        x=x0+(translate*(tx-x0)+spin*(sx-x0))/normalizer
        z=.025+(translate*(tz-.025)+spin*(sz-.025))/normalizer
        down=.095+lift_scale*(down-.095)
        radius=math.hypot(down,z)
        if radius<=.01915:raise ValueError('unreachable wiggle plane')
        wave=math.acos(.01915/radius)+math.atan(z/down)-math.pi/2
        fore,back=planar_inverse(x,math.sqrt(radius*radius-.01915**2))
        for index,angle in ((FORE[leg],fore),(BACK[leg],back),(WIGGLE[leg],wave)):
            raw=zero[index]+SIGNS[index]*angle/RADIANS_PER_TICK
            if not 0<=raw<=1023:raise ValueError(f'joint {index} out of range')
            out[index]=math.floor(raw+.5)
    return tuple(out)
