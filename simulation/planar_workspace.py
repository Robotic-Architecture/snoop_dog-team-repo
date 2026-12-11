"""Provisional simulation-only projection onto the recovery linkage envelope.

This checks planar linkage closure along a synchronous interpolated path. It
does not check the physical assembly branch, asynchronous motors, collisions,
or the existing firmware's separate bench guard; it is not a hardware permit.
"""
import numpy as np

from simulation.geometry import BACK, FORE, RADIANS_PER_TICK
from simulation.telemetry import SIGNS


def project_path(start, target, zero):
    arrays=[np.asarray(a) for a in (start,target,zero)]
    if any(a.shape!=(12,) or not np.issubdtype(a.dtype,np.integer) or
           np.any(a<0) or np.any(a>1023) for a in arrays):
        raise ValueError('expected three 12-element integer tick vectors')
    start,target,zero=[a.astype(int) for a in arrays]
    n=int(np.max(np.abs(target-start)))
    k=np.arange(n+1,dtype=int)[:,None]
    magnitude=np.abs(target-start)
    # Match the recovery guard's integer interpolation.
    positions=start+np.sign(target-start)*((magnitude*k+n//2)//max(n,1))
    q=(positions-zero)*np.asarray(SIGNS)*RADIANS_PER_TICK
    a=q[:,FORE];c=q[:,BACK]
    dx=12.2+40.*(np.sin(a)+np.sin(c))
    dy=40.*(np.cos(a)-np.cos(c))
    d2=dx*dx+dy*dy
    valid=np.all((d2>=25.)&(d2<=75.*75.)&np.isfinite(d2),axis=1)
    invalid=np.flatnonzero(~valid)
    if len(invalid) and invalid[0]==0:
        raise ValueError('initial target outside planar recovery geometry')
    index=int(invalid[0]-1) if len(invalid) else n
    return tuple(int(v) for v in positions[index]), index<n
