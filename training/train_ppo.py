"""Start or resume PPO in provisional simulation; never use on the robot."""
import argparse
import json
import math
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.utils import FloatSchedule
import torch
import yaml

from simulation.snoop_env import SnoopEnv, TASKS
from simulation.trot_residual import TrotResidual, TrotResidualStraight, TrotOmni, TrotOmniCorrected, TrotOmniFootspace
from training.run_inputs import snapshot_inputs, checkpoint_config


class RewardTermsCallback(BaseCallback):
    """Log mean per-step reward components, independently of episode return."""
    def __init__(self):
        super().__init__()
        self.totals={}
        self.counts={}

    def _on_step(self):
        for info in self.locals.get('infos',()):
            for name,value in info.get('reward_terms',{}).items():
                if math.isfinite(float(value)):
                    self.totals[name]=self.totals.get(name,0.)+float(value)
                    self.counts[name]=self.counts.get(name,0)+1
        return True

    def _on_rollout_end(self):
        for name,total in self.totals.items():
            self.logger.record('reward_terms/'+name,total/self.counts[name])
        self.totals.clear()
        self.counts.clear()


def create_model(env, cfg, tensorboard_log=None, device='cpu'):
    return PPO('MlpPolicy', env, learning_rate=cfg['learning_rate'], n_steps=cfg['n_steps'],
               batch_size=cfg['batch_size'], gamma=cfg['gamma'], gae_lambda=cfg['gae_lambda'],
               clip_range=cfg['clip_range'], target_kl=cfg.get('target_kl'),seed=cfg['seed'],
               policy_kwargs={'net_arch': {'pi': cfg['policy_layers'], 'vf': cfg['policy_layers']},
                              'activation_fn': torch.nn.Tanh,
                              'log_std_init': -1.5 if cfg.get('controller') in ('trot-residual','trot-straight','trot-omni','trot-omni-v2','trot-omni-v3') else 0.},
               tensorboard_log=tensorboard_log, verbose=1, device=device)


def reset_transfer_state(model, *, critic=False, optimizer=False):
    """Optionally refresh value prediction/optimizer without changing the actor."""
    if critic:
        # SB3's value output layer uses orthogonal initialization with gain 1.
        with torch.no_grad():
            torch.nn.init.orthogonal_(model.policy.value_net.weight,gain=1.)
            model.policy.value_net.bias.zero_()
    if optimizer:
        model.policy.optimizer.state.clear()


def initialize_straight_actor(model, source):
    """Copy a 47-input residual actor into a 49-input heading-aware actor."""
    old=source.policy.state_dict()
    new=model.policy.state_dict()
    if source.observation_space.shape not in ((47,),(49,)) or model.observation_space.shape!=(49,):
        raise ValueError('expected 47- or 49-input source and 49-input destination')
    for key in new:
        if not (key.startswith('mlp_extractor.policy_net.') or key.startswith('action_net.') or key=='log_std'):
            continue
        if key=='mlp_extractor.policy_net.0.weight':
            if new[key].shape[0]!=old[key].shape[0] or new[key].shape[1] not in (old[key].shape[1],old[key].shape[1]+2):
                raise ValueError('incompatible policy architecture')
            new[key].zero_()
            new[key][:,:old[key].shape[1]].copy_(old[key])
        else:
            if new[key].shape!=old[key].shape:raise ValueError('incompatible policy architecture')
            new[key].copy_(old[key])
    model.policy.load_state_dict(new)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('configs/ppo.yaml'))
    p.add_argument('--output', type=Path, required=True, help='new run directory')
    p.add_argument('--task', choices=TASKS)
    p.add_argument('--controller',choices=['direct','trot-residual','trot-straight','trot-omni','trot-omni-v2','trot-omni-v3'],help='action interface (residual requires trot)')
    p.add_argument('--command-stage',choices=['forward','gentle','lateral','basic','omni','lateral-continuous','omni-continuous','focus-v3'],help='manually selected omni curriculum stage')
    p.add_argument('--learning-rate',type=float,help='override PPO learning rate, including on resume')
    p.add_argument('--clip-range',type=float,help='override PPO clipping range, including on resume')
    p.add_argument('--target-kl',type=float,help='stop PPO optimization epochs early above this KL target')
    p.add_argument('--action-std',type=float,help='set Gaussian policy standard deviation on start or resume')
    p.add_argument('--walk-reward',choices=['legacy','tracking_v2','tracking_v3'],help='walking reward version')
    p.add_argument('--seed', type=int)
    p.add_argument('--sensor-noise', action=argparse.BooleanOptionalAction,default=None,help='add stationary IMU noise estimated from a real hold')
    p.add_argument('--sensor-timing', action=argparse.BooleanOptionalAction,default=None,help='simulate measured sequential servo acquisition')
    p.add_argument('--timing-profile',choices=['legacy','window-disarmed'],default=None,
                   help='servo acquisition timing profile; window-disarmed is provisional')
    p.add_argument('--imu-average',action=argparse.BooleanOptionalAction,default=None,
                   help='average high-rate simulated IMU over each control period (real-motion equivalence remains unverified)')
    p.add_argument('--servo-envelope',action=argparse.BooleanOptionalAction,default=None,help='use an approximate linear servo torque-speed envelope')
    p.add_argument('--workspace-guard',action=argparse.BooleanOptionalAction,default=None,
                   help='project simulated targets onto the provisional planar recovery envelope')
    p.add_argument('--max-step-ticks',type=int,default=None,help='limit simulated target change per control step')
    p.add_argument('--action-delay-ms',type=float,default=None,help='simulate observation-to-target latency within each 50 ms control period')
    p.add_argument('--action-delay-jitter-ms',type=float,default=None,help='sample latency within this plus/minus range at each episode reset')
    p.add_argument('--randomize',action=argparse.BooleanOptionalAction,default=None,help='randomize provisional physical parameters')
    p.add_argument('--randomization-probability',type=float,default=None,
                   help='fraction of randomized episodes when randomization is enabled')
    p.add_argument('--total-timesteps', type=int)
    p.add_argument('--resume', type=Path, help='trusted PPO checkpoint to resume or transfer from')
    p.add_argument('--initialize-from',type=Path,help='initialize trot-straight actor from a trot-residual checkpoint')
    p.add_argument('--use-current-model',action='store_true',help='when resuming, use current model with matching servo calibration')
    p.add_argument('--reset-critic',action='store_true',help='when transferring, reinitialize the value output layer')
    p.add_argument('--reset-optimizer',action='store_true',help='when transferring, clear old optimizer momentum')
    p.add_argument('--device', choices=['cpu','cuda','auto'], default='cpu',
                   help='PyTorch device; MuJoCo simulation remains on CPU')
    args = p.parse_args()
    if any(v is not None and v<=0 for v in (args.learning_rate,args.clip_range,args.target_kl,args.action_std)):
        p.error('learning-rate, clip-range, target-kl and action-std must be positive')
    if args.randomization_probability is not None and not 0<=args.randomization_probability<=1:
        p.error('randomization-probability must be in [0, 1]')
    if args.max_step_ticks is not None and args.max_step_ticks<1:
        p.error('max-step-ticks must be positive')
    if args.action_delay_ms is not None and not 0 <= args.action_delay_ms < 49:
        p.error('action-delay-ms must be in [0, 49)')
    if args.action_delay_jitter_ms is not None and args.action_delay_jitter_ms < 0:
        p.error('action-delay-jitter-ms must be nonnegative')
    if args.resume and args.initialize_from:p.error('choose --resume or --initialize-from')
    if args.initialize_from and not args.initialize_from.is_file():p.error('initialization checkpoint not found')
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA requested but unavailable in this Python environment')
    if args.resume is not None and not args.resume.is_file():
        p.error('resume checkpoint not found')
    if args.resume is None and (args.reset_critic or args.reset_optimizer or args.use_current_model):
        p.error('transfer options require --resume')
    cfg = yaml.safe_load(args.config.read_text())
    source_checkpoint=args.resume or args.initialize_from
    prior=checkpoint_config(source_checkpoint) if source_checkpoint else {}
    if args.task is not None: cfg['task'] = args.task
    elif prior.get('task') in TASKS: cfg['task']=prior['task']
    cfg['controller']=args.controller or prior.get('controller','direct')
    if cfg['controller'] in ('trot-residual','trot-straight','trot-omni','trot-omni-v2','trot-omni-v3') and cfg['task']!='trot':
        p.error('residual controller requires --task trot')
    if args.resume and cfg['controller'] != prior.get('controller','direct'):
        p.error('cannot transfer a checkpoint between different action interfaces')
    if args.initialize_from:
        compatible=((cfg['controller'] in ('trot-straight','trot-omni') and prior.get('controller')=='trot-residual') or
                    (cfg['controller'] in ('trot-omni-v2','trot-omni-v3') and prior.get('controller') in ('trot-omni','trot-omni-v2','trot-omni-v3')))
        if not compatible:p.error('incompatible checkpoint/controller initialization')
    cfg['command_stage']=args.command_stage or prior.get('command_stage','forward')
    for key in ('learning_rate','clip_range','target_kl'):
        value=getattr(args,key)
        if value is not None:cfg[key]=value
        elif key in prior:cfg[key]=prior[key]
    if args.command_stage and cfg['controller'] not in ('trot-omni','trot-omni-v2','trot-omni-v3'):p.error('command-stage requires an omni controller')
    if cfg['command_stage'] in ('lateral-continuous','omni-continuous','focus-v3') and cfg['controller']!='trot-omni-v3':
        p.error('continuous curriculum requires trot-omni-v3')
    cfg['walk_reward']=(args.walk_reward if args.walk_reward is not None else
                        prior.get('walk_reward','legacy') if args.resume else cfg.get('walk_reward','tracking_v2'))
    if cfg['task']=='trot':
        if args.walk_reward=='legacy':p.error('trot requires the tracking_v2 reward')
        cfg['walk_reward']=args.walk_reward or (prior.get('walk_reward','tracking_v2') if args.resume else
                          'tracking_v3' if cfg['controller']=='trot-omni-v3' else 'tracking_v2')
    if args.seed is not None: cfg['seed'] = args.seed
    if args.total_timesteps is not None: cfg['total_timesteps'] = args.total_timesteps
    cfg['device'] = args.device
    for key in ('sensor_noise','sensor_timing','servo_envelope','randomize','workspace_guard'):
        value=getattr(args,key)
        cfg[key]=bool(value if value is not None else prior.get(key,cfg.get(key,False)))
    cfg['timing_profile']=args.timing_profile or prior.get('timing_profile','legacy')
    cfg['randomization_probability']=(args.randomization_probability if args.randomization_probability is not None
                                       else prior.get('randomization_probability',1.))
    cfg['max_step_ticks']=args.max_step_ticks if args.max_step_ticks is not None else prior.get('max_step_ticks')
    cfg['action_delay_ms']=args.action_delay_ms if args.action_delay_ms is not None else prior.get('action_delay_ms',0.)
    cfg['action_delay_jitter_ms']=args.action_delay_jitter_ms if args.action_delay_jitter_ms is not None else prior.get('action_delay_jitter_ms',0.)
    if cfg['action_delay_ms']-cfg['action_delay_jitter_ms'] < 0 or cfg['action_delay_ms']+cfg['action_delay_jitter_ms'] >= 49:
        p.error('delay plus/minus jitter must stay within [0, 49) ms')
    cfg['imu_average']=bool(args.imu_average if args.imu_average is not None else
                            prior.get('imu_average',cfg['controller']=='trot-omni-v3'))
    cfg['resume_checkpoint'] = str(args.resume.resolve()) if args.resume else None
    cfg['initialize_from'] = str(args.initialize_from.resolve()) if args.initialize_from else None
    cfg['use_current_model']=args.use_current_model
    cfg['reset_critic']=args.reset_critic
    cfg['reset_optimizer']=args.reset_optimizer
    cfg['action_std_override']=args.action_std
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'config.json').write_text(json.dumps(cfg, indent=2)+'\n')
    inputs=snapshot_inputs(args.output,source_checkpoint,use_current_model=args.use_current_model)
    def make_env():
        instance=SnoopEnv(task=cfg['task'], randomize=cfg['randomize'],
                                               randomization_probability=cfg['randomization_probability'],
                                               sensor_noise=cfg['sensor_noise'],sensor_timing=cfg['sensor_timing'],
                                               timing_profile=cfg['timing_profile'],
                                               workspace_guard=cfg['workspace_guard'],
                                               max_step_ticks=cfg['max_step_ticks'],
                                               action_delay_ms=cfg['action_delay_ms'],
                                               action_delay_jitter_ms=cfg['action_delay_jitter_ms'],
                                               servo_envelope=cfg['servo_envelope'],walk_reward=cfg['walk_reward'],
                                               imu_average=cfg['imu_average'],**inputs)
        if cfg['controller']=='trot-residual':instance=TrotResidual(instance)
        elif cfg['controller']=='trot-straight':instance=TrotResidualStraight(instance)
        elif cfg['controller']=='trot-omni':instance=TrotOmni(instance,stage=cfg['command_stage'])
        elif cfg['controller']=='trot-omni-v2':instance=TrotOmniCorrected(instance,stage=cfg['command_stage'])
        elif cfg['controller']=='trot-omni-v3':instance=TrotOmniFootspace(instance,stage=cfg['command_stage'])
        return Monitor(instance)
    env = DummyVecEnv([make_env for _ in range(cfg['n_envs'])])
    env.seed(cfg['seed'])
    try:
        if args.resume is None:
            model=create_model(env, cfg, tensorboard_log=str(args.output/'tensorboard'), device=args.device)
            if args.initialize_from:
                source=PPO.load(args.initialize_from,device=args.device)
                initialize_straight_actor(model,source)
        else:
            # SB3 checkpoints can contain executable data: use trusted files.
            # Optimizer state and PPO hyperparameters come from the checkpoint.
            model=PPO.load(args.resume, env=env, device=args.device,
                           tensorboard_log=str(args.output/'tensorboard'))
            if args.learning_rate is not None:
                model.learning_rate=args.learning_rate
                model.lr_schedule=FloatSchedule(args.learning_rate)
            if args.clip_range is not None:model.clip_range=FloatSchedule(args.clip_range)
            if args.target_kl is not None:model.target_kl=args.target_kl
            reset_transfer_state(model,critic=args.reset_critic,optimizer=args.reset_optimizer)
            if cfg['command_stage']!=prior.get('command_stage','forward'):
                # SB3 persists episode summaries inside checkpoints; do not
                # report scores from an earlier command distribution as new.
                if model.ep_info_buffer is not None:model.ep_info_buffer.clear()
                if model.ep_success_buffer is not None:model.ep_success_buffer.clear()
        if args.action_std is not None:
            with torch.no_grad():model.policy.log_std.fill_(math.log(args.action_std))
        # PPO.load restores its own hyperparameters rather than rebuilding
        # them from YAML; record what will actually be used for this run.
        cfg['effective_ppo']={'n_envs':env.num_envs,'n_steps':model.n_steps,
            'batch_size':model.batch_size,'n_epochs':model.n_epochs,
            'learning_rate':float(model.lr_schedule(1.)),
            'clip_range':float(model.clip_range(1.)),
            'target_kl':model.target_kl,'gamma':model.gamma,'gae_lambda':model.gae_lambda,
            'initial_action_std':model.policy.log_std.detach().exp().cpu().tolist()}
        (args.output/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
        checkpoint=CheckpointCallback(save_freq=max(1,100000//cfg['n_envs']),
                                      save_path=str(args.output/'checkpoints'), name_prefix='ppo')
        model.learn(total_timesteps=cfg['total_timesteps'], callback=[checkpoint,RewardTermsCallback()],
                    reset_num_timesteps=args.resume is None)
        model.save(str(args.output/'final'))
    finally:
        env.close()


if __name__ == '__main__':
    main()
