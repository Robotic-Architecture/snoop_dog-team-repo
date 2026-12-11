"""Provisional walking objective for the small WAVEGO model.

Separates linear/yaw tracking, progress and posture. Scales are expressed in
physical units and chosen for Snoop's sub-0.2 m/s command range; they are not
learned parameters and still require empirical evaluation after training.
"""
import numpy as np


def walking_reward_terms(velocity, yaw_rate, command, upright, height,
                         vertical_speed, angular_velocity_xy, effort, action_change):
    velocity=np.asarray(velocity,dtype=float)
    command=np.asarray(command,dtype=float)
    angular_velocity_xy=np.asarray(angular_velocity_xy,dtype=float)
    error=velocity-command[:2]
    linear=1.5*float(np.exp(-np.dot(error,error)/(.08**2)))
    yaw=.25*float(np.exp(-((yaw_rate-command[2])/.3)**2))
    norm=float(np.linalg.norm(command[:2]))
    along=float(np.dot(velocity,command[:2])/norm) if norm>.03 else 0.
    progress=.35*float(np.clip(along/.10,-1.,1.)) if norm>.03 else 0.
    height_penalty=-.35*float(np.clip(((height-.1)/.025)**2,0.,4.))
    orientation_penalty=-.3*float(np.clip(1.-upright,0.,2.))
    vertical_penalty=-.05*float(np.clip((vertical_speed/.2)**2,0.,4.))
    angular_penalty=-.01*float(np.clip(np.dot(angular_velocity_xy,angular_velocity_xy),0.,4.))
    return {'linear_tracking':linear,'yaw_tracking':yaw,'progress':progress,
            'height_penalty':height_penalty,'orientation_penalty':orientation_penalty,
            'vertical_penalty':vertical_penalty,'angular_penalty':angular_penalty,
            'effort_penalty':-.01*effort,'smoothness_penalty':-.02*action_change}


def walking_reward_v3(velocity, yaw_rate, command, upright, height,
                      vertical_speed, angular_velocity_xy, effort, action_change):
    """Command tracking at Snoop scale; no hard cutoff at 0.03 m/s.

    Terms are experimental, not evidence of an optimal or transferable gait.
    """
    velocity=np.asarray(velocity,dtype=float)
    command=np.asarray(command,dtype=float)
    error=velocity-command[:2]
    speed=float(np.linalg.norm(command[:2]))
    # A true stop is distinct from a small movement command. The continuously
    # scaled progress avoids rewarding movement for an actual zero command.
    activity=float(np.clip(speed/.02,0.,1.))
    along=float(np.dot(velocity,command[:2])/max(speed,1e-12)) if speed else 0.
    return {'linear_tracking':1.5*float(np.exp(-np.dot(error,error)/(.06**2))),
            'yaw_tracking':.25*float(np.exp(-((yaw_rate-command[2])/.3)**2)),
            'progress':.9*activity*float(np.clip(along/max(speed,.03),-1.,1.)),
            'height_penalty':-.35*float(np.clip(((height-.1)/.025)**2,0.,4.)),
            'orientation_penalty':-.3*float(np.clip(1.-upright,0.,2.)),
            'vertical_penalty':-.05*float(np.clip((vertical_speed/.2)**2,0.,4.)),
            'angular_penalty':-.01*float(np.clip(np.dot(angular_velocity_xy,angular_velocity_xy),0.,4.)),
            'effort_penalty':-.01*effort,'smoothness_penalty':-.02*action_change}


def diagonal_support(feet):
    """Return the supported diagonal pair, or zero for other contact patterns.

    Leg order is front-left, rear-left, front-right, rear-right.
    """
    feet=np.asarray(feet,dtype=bool)
    if feet.shape!=(4,):raise ValueError('expected four foot contacts')
    if feet[0] and feet[3] and not feet[1] and not feet[2]:return 1
    if feet[1] and feet[2] and not feet[0] and not feet[3]:return 2
    return 0
