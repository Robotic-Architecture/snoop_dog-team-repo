"""Provisional torque-speed envelope for simulation, not hardware control.

Stall torque follows the WAVEGO Pro wiki as selected by the user; no-load speed
comes from the SC09 product page. The straight line between them is an
unmeasured approximation; losses, voltage and temperature are not identified.
"""
import numpy as np


def torque_speed_limits(speed, stall_torque, no_load_speed):
    speed=np.asarray(speed,dtype=float)
    stall=np.asarray(stall_torque,dtype=float)
    if no_load_speed<=0 or np.any(stall<=0) or not np.isfinite(speed).all():
        raise ValueError('invalid torque-speed inputs')
    positive=stall*np.clip(1.-speed/no_load_speed,0.,1.)
    negative=-stall*np.clip(1.+speed/no_load_speed,0.,1.)
    return negative,positive
