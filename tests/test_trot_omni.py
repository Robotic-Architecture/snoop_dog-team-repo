import numpy as np
import mujoco
from simulation.snoop_env import SnoopEnv
from simulation.trot_residual import TrotOmni, TrotResidual


def make(stage='omni'):
    return TrotOmni(SnoopEnv(task='trot',horizon=160,servo_envelope=True),stage=stage)


def test_forward_reference_matches_existing_controller():
    a=make('forward');b=TrotResidual(SnoopEnv(task='trot',servo_envelope=True))
    try:
        a.reset(seed=1);b.reset(seed=1)
        for phase in np.linspace(0,.99,10):
            a.phase=b.phase=float(phase)
            np.testing.assert_allclose(a.reference_action(),b.reference_action(),atol=1e-12)
    finally:a.close();b.close()


def test_command_slew_and_rotation_heading_goal():
    env=make()
    try:
        obs,_=env.reset(seed=3)
        assert obs.shape==(49,)
        env.target_command=np.array([0.,.06,.25]);env.next_command_step=1000
        before=env.env.command.copy()
        obs,_,_,_,info=env.step(np.zeros(12))
        assert np.max(np.abs(env.env.command-before))<=.04+1e-9
        assert env.desired_heading>env.initial_heading
        np.testing.assert_allclose(obs[42:45],env.env.command,atol=1e-6)
        assert info['command_stage']=='omni'
    finally:env.close()


def test_reference_directions_have_expected_initial_sign():
    for cmd,axis in [([.1,0,0],0),([-.07,0,0],0),([0,.06,0],1),([0,-.06,0],1)]:
        env=make()
        try:
            env.reset(seed=1);env.env.command[:]=cmd
            env.target_command=np.asarray(cmd,dtype=float);env.next_command_step=1000
            for _ in range(50):
                _,_,term,trunc,_=env.step(np.zeros(12))
                assert not (term or trunc)
            assert env.env.data.qpos[axis]*cmd[axis]>.001
        finally:env.close()


def test_gentle_curriculum_keeps_forward_and_limits_new_commands():
    env=make('gentle')
    try:
        env.reset(seed=7)
        seen=set()
        for _ in range(500):
            env._choose_command()
            cmd=env.target_command
            seen.add(tuple(cmd))
            assert cmd[0]==.1 and abs(cmd[1])<=.02 and abs(cmd[2])<=.08
        assert len(seen)==5
    finally:env.close()


def test_corrected_pure_turn_reference_tracks_requested_direction():
    from simulation.trot_residual import TrotOmniCorrected
    for yaw in (.25,-.25):
        env=TrotOmniCorrected(SnoopEnv(task='trot',horizon=160,servo_envelope=True),stage='gentle')
        try:
            env.reset(seed=1)
            env.target_command=np.array([0.,0.,yaw]);env.next_command_step=1000
            angles=[]
            for _ in range(120):
                _,_,term,trunc,_=env.step(np.zeros(12))
                assert not(term or trunc)
                r=env.env.data.body('base').xmat.reshape(3,3)
                angles.append(np.arctan2(r[1,0],r[0,0]))
            assert np.unwrap([0.]+angles)[-1]*yaw>0.1
        finally:env.close()


def test_lateral_curriculum_preserves_forward_and_limits_new_speeds():
    env=make('lateral')
    try:
        env.reset(seed=7)
        seen=set()
        for _ in range(500):
            env._choose_command()
            x,y,yaw=env.target_command
            seen.add((x,y,yaw))
            assert 0<=x<=.1 and abs(y)<=.03 and abs(yaw)<=.08
        assert (0.,.03,0.) in seen and (0.,-.03,0.) in seen and (.1,0.,0.) in seen
    finally:env.close()
