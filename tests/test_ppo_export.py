import tempfile
import json
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import torch
import onnxruntime as ort
import yaml
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3 import PPO
from simulation.snoop_env import SnoopEnv
from training.train_ppo import create_model, main as train_main, reset_transfer_state
from policies.export_sb3 import export_policy
from training.evaluate_ppo import evaluate, main as evaluate_main, saturated_motor_count
from training.run_inputs import snapshot_inputs,checkpoint_inputs


class PpoExportTests(unittest.TestCase):
    def test_49_observation_actor_export_without_learning(self):
        from simulation.trot_residual import TrotOmniFootspace
        cfg=yaml.safe_load(Path('configs/ppo.yaml').read_text());cfg['controller']='trot-omni-v3'
        env=DummyVecEnv([lambda:TrotOmniFootspace(SnoopEnv(task='trot',walk_reward='tracking_v3'),stage='forward')])
        try:
            model=create_model(env,cfg);obs=env.reset()
            expected,_=model.predict(obs,deterministic=True)
            with tempfile.TemporaryDirectory() as root:
                output=Path(root)/'export';meta=export_policy(model.policy,output)
                actual=ort.InferenceSession(str(output/'ppo_actor.onnx'),providers=['CPUExecutionProvider']).run(None,{'observation':obs})[0]
                np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-6)
                self.assertEqual(meta['observation_dim'],49)
                self.assertEqual(model.num_timesteps,0)
        finally:env.close()

    def test_initialized_policy_onnx_matches_sb3_without_learning(self):
        cfg=yaml.safe_load(Path('configs/ppo.yaml').read_text())
        env=DummyVecEnv([lambda:SnoopEnv()])
        try:
            model=create_model(env,cfg)
            obs=env.reset()
            expected,_=model.predict(obs,deterministic=True)
            with tempfile.TemporaryDirectory() as root:
                output=Path(root)/'export'
                meta=export_policy(model.policy,output)
                actual=ort.InferenceSession(str(output/'ppo_actor.onnx'),providers=['CPUExecutionProvider']).run(None,{'observation':obs})[0]
                np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-6)
                self.assertLess(meta['max_abs_onnx_error'],1e-5)
                self.assertEqual(model.num_timesteps,0)
        finally:env.close()

    def test_checkpoint_reload_and_evaluation_without_learning(self):
        cfg=yaml.safe_load(Path('configs/ppo.yaml').read_text())
        env=DummyVecEnv([lambda:SnoopEnv(task='stand')])
        resumed_env=DummyVecEnv([lambda:SnoopEnv(task='walk')])
        try:
            model=create_model(env,cfg)
            obs=env.reset()
            expected,_=model.predict(obs,deterministic=True)
            with tempfile.TemporaryDirectory() as root:
                path=Path(root)/'untrained.zip'
                model.save(path)
                restored=PPO.load(path,env=resumed_env,device='cpu')
                actual,_=restored.predict(obs,deterministic=True)
                np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-7)
                report=evaluate(restored,'walk',episodes=2,seed=10,horizon=10)
                self.assertEqual(len(report['episodes']),2)
                self.assertTrue(all(r['observation_valid'] for r in report['episodes']))
                self.assertTrue(all(r['steps']<=10 for r in report['episodes']))
                self.assertIsNone(report['successes'])  # no defined success threshold for walk
                self.assertTrue(all(r['mean_horizontal_tracking_error_m_s']>=0 for r in report['episodes']))
                self.assertTrue(all(r['sampled_peak_joint_speed_rad_s']>=0 for r in report['episodes']))
                self.assertTrue(all(0<=r['sampled_fraction_torque_saturated']<=1 for r in report['episodes']))
                self.assertTrue(all(len(r['command_vx_vy_yaw'])==3 for r in report['episodes']))
                self.assertEqual(restored.num_timesteps,0)
        finally:
            env.close();resumed_env.close()

    def test_resume_cli_passes_additional_steps_without_optimizing(self):
        cfg=yaml.safe_load(Path('configs/ppo.yaml').read_text())
        cfg['n_envs']=1
        env=DummyVecEnv([lambda:SnoopEnv()])
        try:
            model=create_model(env,cfg)
            with tempfile.TemporaryDirectory() as root:
                root=Path(root);checkpoint=root/'checkpoint.zip';model.save(checkpoint)
                config=root/'config.yaml';config.write_text(yaml.safe_dump(cfg))
                output=root/'resumed'
                args=['train_ppo','--config',str(config),'--task','walk',
                      '--resume',str(checkpoint),'--output',str(output),
                      '--total-timesteps','1024']
                # The optimizer is deliberately never called.
                with patch.object(sys,'argv',args), patch.object(PPO,'learn',autospec=True) as learn:
                    train_main()
                self.assertEqual(learn.call_args.kwargs['total_timesteps'],1024)
                self.assertFalse(learn.call_args.kwargs['reset_num_timesteps'])
                saved=json.loads((output/'config.json').read_text())
                self.assertEqual(saved['task'],'walk')
                self.assertEqual(saved['resume_checkpoint'],str(checkpoint))
                self.assertTrue((output/'final.zip').exists())
                inputs,changed=checkpoint_inputs(output/'final.zip')
                self.assertEqual(changed,[])
                self.assertTrue(all(path.is_file() for path in inputs.values()))
        finally:
            env.close()

    def test_run_snapshot_is_reused_and_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);original=root/'original';original.mkdir()
            source=snapshot_inputs(original)
            checkpoint=original/'final.zip';checkpoint.touch()
            resumed=root/'resumed';resumed.mkdir()
            copied=snapshot_inputs(resumed,checkpoint)
            self.assertEqual({k:p.read_bytes() for k,p in source.items()},
                             {k:p.read_bytes() for k,p in copied.items()})
            (resumed/'final.zip').touch()
            copied['servo_path'].write_text('changed')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                checkpoint_inputs(resumed/'final.zip')

    def test_transfer_can_select_current_model_with_matching_calibration(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);source_dir=root/'source';source_dir.mkdir()
            original=snapshot_inputs(source_dir)
            checkpoint=source_dir/'final.zip';checkpoint.touch()
            alternative=root/'current.xml';alternative.write_bytes(original['model_path'].read_bytes()+b'\n')
            target=root/'transfer';target.mkdir()
            with patch.dict('training.run_inputs.DEFAULTS',{'model_path':alternative}):
                result=snapshot_inputs(target,checkpoint,use_current_model=True)
            self.assertEqual(result['model_path'].read_bytes(),alternative.read_bytes())
            self.assertEqual(result['servo_path'].read_bytes(),original['servo_path'].read_bytes())

    def test_evaluation_reports_simulated_targets_outside_bench_envelope(self):
        class MaximumPolicy:
            def predict(self,obs,deterministic=True):
                return np.ones(12,dtype=np.float32),None
        report=evaluate(MaximumPolicy(),'stand',episodes=1,horizon=2)
        comparison=report['episodes'][0]['bench_comparison']
        self.assertGreater(comparison['max_anchor_delta_ticks'],comparison['radius_ticks'])
        self.assertGreater(comparison['max_step_delta_ticks'],comparison['step_ticks'])
        self.assertGreater(comparison['fraction_outside_radius'],0)
        self.assertGreater(comparison['fraction_outside_step'],0)

    def test_saturation_uses_bound_for_torque_direction(self):
        # Asymmetric bounds arise from the speed-dependent servo envelope.
        forces=np.array([.049,-.049,.03,0.])
        bounds=np.array([[-.2,.05],[-.05,.2],[-.2,.05],[-.2,0.]])
        self.assertEqual(saturated_motor_count(forces,bounds),0)
        forces[:2]=[.05,-.05]
        self.assertEqual(saturated_motor_count(forces,bounds),2)

    def test_transfer_reset_keeps_actor_actions_unchanged(self):
        cfg=yaml.safe_load(Path('configs/ppo.yaml').read_text())
        env=DummyVecEnv([lambda:SnoopEnv()])
        try:
            model=create_model(env,cfg);obs=env.reset()
            before,_=model.predict(obs,deterministic=True)
            old_value=model.policy.value_net.weight.detach().clone()
            # Populate state without performing any optimizer step.
            parameter=next(model.policy.parameters())
            model.policy.optimizer.state[parameter]['marker']=1
            reset_transfer_state(model,critic=True,optimizer=True)
            after,_=model.predict(obs,deterministic=True)
            np.testing.assert_array_equal(before,after)
            self.assertFalse(torch.equal(old_value,model.policy.value_net.weight.detach()))
            self.assertEqual(len(model.policy.optimizer.state),0)
            self.assertEqual(model.num_timesteps,0)
        finally:env.close()

    def test_resume_and_evaluation_inherit_recorded_sensor_profile(self):
        cfg=yaml.safe_load(Path('configs/ppo.yaml').read_text());cfg['n_envs']=1
        env=DummyVecEnv([lambda:SnoopEnv()])
        try:
            model=create_model(env,cfg)
            with tempfile.TemporaryDirectory() as root:
                root=Path(root);source=root/'source';source.mkdir()
                checkpoint=source/'final.zip';model.save(checkpoint)
                snapshot_inputs(source)
                (source/'config.json').write_text(json.dumps({'task':'walk','sensor_noise':True,
                                                              'sensor_timing':True,'servo_envelope':True,'randomize':True}))
                config=root/'defaults.yaml';config.write_text(yaml.safe_dump(cfg))
                output=root/'resumed'
                args=['train_ppo','--config',str(config),'--resume',str(checkpoint),'--output',str(output)]
                with patch.object(sys,'argv',args),patch.object(PPO,'learn',autospec=True):
                    train_main()
                restored=json.loads((output/'config.json').read_text())
                self.assertEqual(restored['task'],'walk')
                self.assertTrue(restored['sensor_noise'] and restored['sensor_timing'] and restored['randomize'])
                self.assertTrue(restored['servo_envelope'])
                self.assertEqual(restored['walk_reward'],'legacy')
                args=['evaluate_ppo','--checkpoint',str(checkpoint),'--task','walk']
                with patch.object(sys,'argv',args),patch('training.evaluate_ppo.evaluate',return_value={}) as run:
                    evaluate_main()
                self.assertTrue(run.call_args.kwargs['sensor_noise'])
                self.assertTrue(run.call_args.kwargs['sensor_timing'])
                self.assertTrue(run.call_args.kwargs['servo_envelope'])
                self.assertEqual(run.call_args.kwargs['walk_reward'],'legacy')
        finally:env.close()
