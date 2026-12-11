import json
from pathlib import Path
import sys
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import yaml
from simulation.snoop_env import SnoopEnv
from simulation.trot_residual import TrotOmniCorrected
from training.prepare_omni_v3 import main
from training.run_inputs import snapshot_inputs,checkpoint_inputs
from training.train_ppo import create_model


def test_prepare_transfer_and_zero_reference_without_training(tmp_path,monkeypatch):
    cfg=yaml.safe_load(Path('configs/ppo.yaml').read_text());cfg.update(task='trot',controller='trot-omni-v2')
    source=tmp_path/'source';source.mkdir()
    snapshot_inputs(source);(source/'config.json').write_text(json.dumps(cfg))
    env=DummyVecEnv([lambda:TrotOmniCorrected(SnoopEnv(task='trot'),stage='forward')])
    try:
        model=create_model(env,cfg);model.save(source/'final.zip')
        obs=env.reset();expected,_=model.predict(obs,deterministic=True)
        for mode in ('transfer','reference'):
            out=tmp_path/mode
            monkeypatch.setattr(sys,'argv',['prepare','--checkpoint',str(source/'final.zip'),'--output',str(out),'--actor-initialization',mode])
            main()
            restored=PPO.load(out/'prepared.zip',device='cpu');actual,_=restored.predict(obs,deterministic=True)
            if mode=='transfer':np.testing.assert_array_equal(actual,expected)
            else:np.testing.assert_array_equal(actual,np.zeros_like(actual))
            assert restored.num_timesteps==0
            np.testing.assert_allclose(restored.policy.log_std.detach().exp().numpy(),.15,rtol=1e-6)
            saved=json.loads((out/'config.json').read_text())
            assert saved['actor_initialization']==mode and saved['imu_average'] and saved['walk_reward']=='tracking_v3'
            _,changed=checkpoint_inputs(out/'prepared.zip');assert changed==[]
    finally:env.close()
