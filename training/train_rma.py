"""Experimental two-stage RMA-style trainer on the provisional simulator.

This executable performs optimization when invoked. Never use on hardware.
Load only your own trusted SB3 checkpoints; they may contain executable data.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from policies.rma import HistoryBuffer
from training.rma_components import HistoryEncoder, PrivilegedEnv, TeacherFeatures
from simulation.snoop_env import TASKS
from training.run_inputs import snapshot_inputs, checkpoint_config, digest


def make_teacher(env, seed, device='cpu'):
    return PPO('MultiInputPolicy',env,n_steps=256,batch_size=256,learning_rate=3e-4,
               gamma=.99,gae_lambda=.95,clip_range=.2,seed=seed,device=device,
               policy_kwargs={'features_extractor_class':TeacherFeatures,
                              'net_arch':{'pi':[256,128,64],'vf':[256,128,64]},
                              'activation_fn':nn.Tanh},verbose=1)


def train_adaptation(teacher, env, steps, seed, output, device='cpu'):
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    net=HistoryEncoder().to(device);optimizer=torch.optim.Adam(net.parameters(),lr=3e-4)
    history=HistoryBuffer(10);observation,_=env.reset(seed=seed)
    xbuf=[];ybuf=[];losses=[]
    for _ in range(steps):
        actor_obs=observation['observation']
        history.append(actor_obs,actor_obs[30:42])
        with torch.no_grad():
            privileged=torch.from_numpy(observation['privileged']).unsqueeze(0).to(teacher.device)
            latent=teacher.policy.features_extractor.privileged_encoder(privileged)[0].cpu().numpy()
        xbuf.append(history.data.numpy().copy());ybuf.append(latent.copy())
        action,_=teacher.predict(observation,deterministic=False)
        observation,_,terminated,truncated,_=env.step(action)
        if terminated or truncated:
            observation,_=env.reset();history.reset()
        if len(xbuf)>=256:
            x=np.asarray(xbuf,dtype=np.float32);y=np.asarray(ybuf,dtype=np.float32)
            for _ in range(4):
                ids=rng.choice(len(x),size=128,replace=False)
                pred=net(torch.from_numpy(x[ids]).to(device))
                loss=nn.functional.mse_loss(pred,torch.from_numpy(y[ids]).to(device))
                optimizer.zero_grad();loss.backward();optimizer.step();losses.append(float(loss.detach()))
            xbuf.clear();ybuf.clear()
    torch.save(net.state_dict(),output/'history_encoder.pt')
    (output/'adaptation_metrics.json').write_text(json.dumps({'samples':steps,'updates':len(losses),
        'last_loss':losses[-1] if losses else None,'history_length':10,'latent_dim':16},indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['teacher','adapt'],required=True)
    p.add_argument('--task',choices=TASKS)
    p.add_argument('--walk-reward',choices=['legacy','tracking_v2'])
    p.add_argument('--teacher',type=Path,help='trusted teacher checkpoint for adapt stage')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=2000000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--sensor-noise',action=argparse.BooleanOptionalAction,default=None,help='add stationary IMU noise estimated from a real hold')
    p.add_argument('--sensor-timing',action=argparse.BooleanOptionalAction,default=None,help='simulate measured sequential servo acquisition')
    p.add_argument('--servo-envelope',action=argparse.BooleanOptionalAction,default=None,help='use an approximate linear servo torque-speed envelope')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu',help='PyTorch device; MuJoCo remains on CPU')
    a=p.parse_args()
    if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA requested but unavailable in this Python environment')
    if a.steps<256:p.error('--steps must be at least 256')
    if a.stage=='adapt' and a.teacher is None:p.error('--teacher is required for adaptation')
    if a.stage=='adapt' and not a.teacher.is_file():p.error('teacher checkpoint not found')
    prior=checkpoint_config(a.teacher) if a.stage=='adapt' else {}
    if a.task is None:a.task=prior.get('task','stand')
    if a.walk_reward is None:a.walk_reward=prior.get('walk_reward','legacy') if a.stage=='adapt' else 'tracking_v2'
    if a.task=='trot':
        if a.walk_reward=='legacy':a.walk_reward='tracking_v2'
    for key in ('sensor_noise','sensor_timing','servo_envelope'):
        if getattr(a,key) is None:setattr(a,key,bool(prior.get(key,False)))
    a.output.mkdir(parents=True,exist_ok=False)
    config=vars(a).copy()
    config['teacher_sha256']=digest(a.teacher) if a.stage=='adapt' else None
    (a.output/'config.json').write_text(json.dumps(config,indent=2,default=str)+'\n')
    inputs=snapshot_inputs(a.output,a.teacher if a.stage=='adapt' else None)
    if a.stage=='teacher':
        env=DummyVecEnv([lambda:PrivilegedEnv(a.task,sensor_noise=a.sensor_noise,
                                              sensor_timing=a.sensor_timing,servo_envelope=a.servo_envelope,
                                              walk_reward=a.walk_reward,**inputs) for _ in range(4)])
        try:
            model=make_teacher(env,a.seed,device=a.device)
            checkpoint=CheckpointCallback(save_freq=25000,save_path=str(a.output/'checkpoints'),
                                          name_prefix='teacher')
            model.learn(total_timesteps=a.steps,callback=checkpoint)
            model.save(str(a.output/'teacher'))
        finally:env.close()
    else:
        env=PrivilegedEnv(a.task,sensor_noise=a.sensor_noise,sensor_timing=a.sensor_timing,
                          servo_envelope=a.servo_envelope,walk_reward=a.walk_reward,**inputs)
        try:
            model=PPO.load(a.teacher,env=env,device=a.device)
            train_adaptation(model,env,a.steps,a.seed,a.output,device=a.device)
        finally:env.close()


if __name__=='__main__':main()
