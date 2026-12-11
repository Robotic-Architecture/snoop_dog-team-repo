"""Planar WAVEGO Pro stock-linkage kinematics, in metres and radians.

The equations model the branch used by the stock firmware. They describe the
nominal linkage, not measured clearances, loads or physical assembly on Snoop.
"""
import math
from simulation.geometry import planar_forward

S=.0122
A=B=.040
C=.0398153
D=.031775
E=.0308076


def _acos(value):
    if not math.isfinite(value) or value < -1-1e-10 or value > 1+1e-10:
        raise ValueError('unreachable point')
    return math.acos(max(-1.,min(1.,value)))


def _asin(value):
    if not math.isfinite(value) or value < -1-1e-10 or value > 1+1e-10:
        raise ValueError('unreachable point')
    return math.asin(max(-1.,min(1.,value)))


def planar_inverse(x, y):
    """Firmware leg-plane foot (forward x, downward y) -> fore/back angles."""
    if not math.isfinite(x) or not math.isfinite(y) or y <= 0:
        raise ValueError('invalid foot position')
    distance=math.hypot(x+S/2,y)
    beta=_acos((distance**2+A**2-(C+D)**2-E**2)/(2*distance*A))-math.atan((x+S/2)/y)
    nu=math.pi-math.atan((C+D)/E)-_asin((y-math.cos(beta)*A)/math.hypot(E,C+D))
    knee_x=x+math.cos(nu)*E-math.sin(nu)*D
    knee_y=y-math.sin(nu)*E-math.cos(nu)*D
    if abs(knee_y)<1e-12:raise ValueError('singular intermediate point')
    dist=math.hypot(knee_y,knee_x-S/2)
    if dist<1e-12:raise ValueError('singular linkage')
    fore=math.atan((knee_x-S/2)/knee_y)+_acos((A*A-B*B+dist*dist)/(2*A*dist))
    result=planar_forward(fore,beta)
    if math.hypot(result.x-x,result.y-y)>1e-8:
        raise ValueError('point not on the selected assembly branch')
    return fore,beta


def passive_angles(fore, back):
    """Absolute link angles of the fore rod and back shank in MJCF plane."""
    ax,ay=-S/2-A*math.sin(fore), A*math.cos(fore)
    bx,by=S/2+A*math.sin(back), A*math.cos(back)
    dx,dy=bx-ax,by-ay
    distance=math.hypot(dx,dy)
    if distance <= abs(B-C) or distance >= B+C:raise ValueError('singular linkage')
    along=(B*B-C*C+distance*distance)/(2*distance)
    height=math.sqrt(max(0.,B*B-along*along))
    kx=ax+along*dx/distance-height*dy/distance
    ky=ay+along*dy/distance+height*dx/distance
    return math.atan2(-(kx-ax),ky-ay),math.atan2(-(kx-bx),ky-by)
