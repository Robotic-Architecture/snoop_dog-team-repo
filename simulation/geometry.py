"""Provisional planar linkage geometry for recovery analysis, in metres.

This describes the stock firmware's geometry and one assembly branch; physical
linkage branch, collisions, and the 3-D chassis mounting remain unverified.
"""
from dataclasses import dataclass
import math

import numpy as np

from .telemetry import SIGNS

RADIANS_PER_TICK = 5 * math.pi / (3 * 1024)
FORE = (0, 4, 6, 10)
BACK = (1, 5, 7, 11)


@dataclass(frozen=True)
class PlanarPose:
    x: float             # stock IK longitudinal axis
    y: float             # stock IK downwards in leg plane
    separation: float    # distance between the two horn endpoints
    triangle_height: float  # distance to circle-intersection chord; zero is singular


def planar_forward(fore: float, back: float) -> PlanarPose:
    """Stock motor angles in radians -> foot in local linkage plane.

    Circle intersection uses the branch whose downward knee corresponds to the
    stock nominal IK solution. Other physical assembly branches are excluded.
    """
    if not math.isfinite(fore) or not math.isfinite(back):
        raise ValueError('non-finite motor angle')
    s, a, b, c, d, e = .0122, .040, .040, .0398153, .031775, .0308076
    ax, ay = -s/2-a*math.sin(fore), a*math.cos(fore)
    bx, by = s/2+a*math.sin(back), a*math.cos(back)
    dx, dy = bx-ax, by-ay
    r = math.hypot(dx, dy)
    if r <= abs(b-c) or r >= b+c:
        raise ValueError('unreachable or singular linkage')
    along = (b*b-c*c+r*r)/(2*r)
    height_sq = b*b-along*along
    if height_sq <= 0:
        raise ValueError('singular linkage')
    h = math.sqrt(height_sq)
    kx, ky = ax+along*dx/r-h*dy/r, ay+along*dy/r+h*dx/r
    vx, vy = (kx-bx)/c, (ky-by)/c
    return PlanarPose(-(kx+d*vx+e*vy), ky+d*vy-e*vx, r, h)


def recovery_path(start, goal, zero, signs=SIGNS):
    """Reproduce firmware integer interpolation, without asserting safety."""
    arrays = [tuple(x) for x in (start, goal, zero, signs)]
    if any(len(x) != 12 for x in arrays):
        raise ValueError('expected 12 entries')
    p, g, z, s = arrays
    if any(type(x) is not int or not 0 <= x <= 1023 for a in (p, g, z) for x in a):
        raise ValueError('invalid ticks')
    if any(x not in (-1, 1) for x in s):
        raise ValueError('invalid sign')
    length = max(abs(a-b) for a,b in zip(p,g))
    if length > 160:
        raise ValueError('outside current firmware recovery envelope')
    result = []
    for k in range(length+1):
        ticks = tuple(a + (1 if b >= a else -1) * ((abs(b-a)*k+length//2)//length if length else 0)
                      for a,b in zip(p,g))
        q = tuple(sign * (tick-mid) * RADIANS_PER_TICK for tick,mid,sign in zip(ticks,z,s))
        result.append(tuple(planar_forward(q[f], q[b]) for f,b in zip(FORE,BACK)))
    return result


def planar_jacobian(fore, back, step=1e-6):
    if not math.isfinite(step) or step <= 0:
        raise ValueError('invalid difference step')
    def xy(a,b):
        p = planar_forward(a,b)
        return np.array([p.x,p.y])
    return np.column_stack(((xy(fore+step,back)-xy(fore-step,back))/(2*step),
                            (xy(fore,back+step)-xy(fore,back-step))/(2*step)))
