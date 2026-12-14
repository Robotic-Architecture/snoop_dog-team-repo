"""Inspect the locally cloned Puppy-Locomotion policy without robot access.

This imports the reference implementation and loads tensors with
``weights_only=True``. It does not deploy or operate hardware.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    from rl_utils.modules import ActorCritic
    from real_deployment.wavego_flat_config import WavegoFlatCfg, WavegoFlatCfgPPO

    cfg, policy_cfg = WavegoFlatCfg(), WavegoFlatCfgPPO.policy
    network = ActorCritic(cfg.customize.obs_shape_dict, cfg.env.num_observations, 12,
                          actor_hidden_dims=policy_cfg.actor_hidden_dims,
                          critic_hidden_dims=policy_cfg.critic_hidden_dims,
                          activation=policy_cfg.activation)
    checkpoint = torch.load(args.model, map_location='cpu', weights_only=True)
    network.load_state_dict(checkpoint['model_state_dict'], strict=True)
    network.eval()
    obs = {'obs_tensor': torch.zeros(1, cfg.env.num_observations),
           'rma_obs_mem': torch.zeros(1, *cfg.customize.obs_shape_dict['rma_obs_mem'])}
    with torch.inference_mode():
        action = network.act_inference(obs)
    if action.shape != (1, 12) or not torch.isfinite(action).all():
        raise ValueError('invalid reference inference output')
    report = {'repository': str(repo), 'model': str(args.model.resolve()),
              'model_sha256': hashlib.sha256(args.model.read_bytes()).hexdigest(),
              'iteration': checkpoint.get('iter'), 'load': 'weights_only; strict state dict',
              'observation_dimensions': cfg.env.num_observations,
              'history_shape': list(cfg.customize.obs_shape_dict['rma_obs_mem']),
              'action_dimensions': 12, 'action_scale_rad': cfg.control.action_scale,
              'training_period_s': cfg.sim.dt*cfg.control.decimation,
              'zero_observation_action': action.flatten().tolist(),
              'note': 'Offline synthetic observation; no inference on the robot.'}
    result = json.dumps(report, indent=2, allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as out:
            out.write(result)
    print(result, end='')


if __name__ == '__main__':
    main()
