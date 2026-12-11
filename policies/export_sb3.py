"""Export an SB3 PPO actor to ONNX. Only load checkpoints you trust."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from training.run_inputs import checkpoint_config


class DeterministicActor(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, observation):
        features = self.policy.extract_features(observation)
        latent = self.policy.mlp_extractor.forward_actor(features)
        return torch.clamp(self.policy.action_net(latent), -1., 1.)


def export_policy(policy, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    path = output/'ppo_actor.onnx'
    obs_shape=tuple(policy.observation_space.shape)
    action_shape=tuple(policy.action_space.shape)
    if len(obs_shape)!=1 or action_shape!=(12,):
        raise ValueError('expected flat observation and 12-dimensional action')
    obs_dim=obs_shape[0]
    policy.eval()
    wrapper = DeterministicActor(policy).eval()
    torch.onnx.export(wrapper, torch.zeros(1,obs_dim), str(path), opset_version=17,
                      input_names=['observation'], output_names=['action'],
                      dynamic_axes={'observation':{0:'batch'},'action':{0:'batch'}}, dynamo=False)
    onnx.checker.check_model(onnx.load(str(path)))
    samples=np.random.default_rng(42).normal(size=(64,obs_dim)).astype(np.float32)
    with torch.inference_mode(): expected=wrapper(torch.from_numpy(samples)).numpy()
    actual=ort.InferenceSession(str(path),providers=['CPUExecutionProvider']).run(None,{'observation':samples})[0]
    error=float(np.max(np.abs(expected-actual)))
    if error > 1e-5 or not np.isfinite(actual).all():
        raise ValueError(f'ONNX parity failed: {error}')
    metadata={'schema_version':1,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
              'observation_dim':obs_dim,'action_dim':12,'dtype':'float32',
              'action_clip':[-1,1],'observation_normalization':'none',
              'actor_only':True,
              'model_status':'provisional; hardware deployment forbidden',
              'max_abs_onnx_error':error}
    (output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return metadata


def main():
    from stable_baselines3 import PPO
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True,help='trusted local SB3 checkpoint only')
    p.add_argument('--output',type=Path,required=True,help='new output directory')
    args=p.parse_args()
    # Loading without an environment allows residual policies with 47/49
    # observations to export. The ONNX is the actor only: it is not the
    # gait generator, heading estimator or complete robot controller.
    model=PPO.load(args.checkpoint,device='cpu')
    metadata=export_policy(model.policy,args.output)
    cfg=checkpoint_config(args.checkpoint)
    metadata['controller']=cfg.get('controller','direct')
    metadata['actor_only']=True
    metadata['required_external_components']=('reference gait and heading estimator'
        if metadata['controller'].startswith('trot-') else 'observation pipeline')
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2))


if __name__ == '__main__':main()
