import unittest
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3 import PPO
from training.rma_components import PrivilegedEnv, HistoryEncoder, StudentActor
from training.train_rma import make_teacher, main as rma_main
from training.run_inputs import checkpoint_inputs
from training.evaluate_ppo import evaluate
from training.evaluate_rma import RmaPolicy,main as evaluate_rma_main


class RmaPipelineTests(unittest.TestCase):
    def test_teacher_and_student_forward_without_training(self):
        check_env(PrivilegedEnv(),warn=True)
        env=DummyVecEnv([lambda:PrivilegedEnv()])
        try:
            model=make_teacher(env,7)
            observation=env.reset()
            action,_=model.predict(observation,deterministic=True)
            self.assertEqual(action.shape,(1,12))
            self.assertTrue(np.isfinite(action).all())
            student=StudentActor(model.policy,HistoryEncoder()).eval()
            with torch.no_grad():output=student(torch.zeros((2,45)),torch.zeros((2,10,57)))
            self.assertEqual(tuple(output.shape),(2,12))
            self.assertTrue(torch.isfinite(output).all())
            self.assertEqual(model.num_timesteps,0)
        finally:env.close()

    def test_untrained_student_onnx_parity(self):
        from policies.export_rma import export_student
        env=DummyVecEnv([lambda:PrivilegedEnv()])
        try:
            model=make_teacher(env,11)
            with tempfile.TemporaryDirectory() as root:
                meta=export_student(StudentActor(model.policy,HistoryEncoder()),Path(root)/'onnx')
                self.assertLess(meta['max_abs_onnx_error'],1e-5)
                self.assertEqual(model.num_timesteps,0)
        finally:env.close()

    def test_two_stage_cli_plumbing_without_training(self):
        # Both optimization entry points are replaced; this test only checks
        # checkpoint and environment wiring and performs zero learning steps.
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);teacher_dir=root/'teacher';adapt_dir=root/'adapt'
            teacher_args=['train_rma','--stage','teacher','--task','walk',
                          '--sensor-noise','--sensor-timing','--servo-envelope','--steps','256','--output',str(teacher_dir)]
            with patch.object(sys,'argv',teacher_args), patch.object(PPO,'learn',autospec=True) as learn:
                rma_main()
            self.assertEqual(learn.call_count,1)
            checkpoint=teacher_dir/'teacher.zip'
            self.assertTrue(checkpoint.is_file())
            teacher_inputs,_=checkpoint_inputs(checkpoint)
            adapt_args=['train_rma','--stage','adapt',
                        '--steps','256','--teacher',str(checkpoint),'--output',str(adapt_dir)]
            with patch.object(sys,'argv',adapt_args), patch('training.train_rma.train_adaptation') as adapt:
                rma_main()
            self.assertEqual(adapt.call_count,1)
            self.assertEqual(adapt.call_args.args[0].num_timesteps,0)
            env=adapt.call_args.args[1].env
            self.assertEqual(env.task,'walk')
            self.assertTrue(env.sensor_noise and env.sensor_timing and env.servo_envelope)
            self.assertEqual(env.walk_reward,'tracking_v2')
            (adapt_dir/'final.zip').touch()
            adapt_inputs,_=checkpoint_inputs(adapt_dir/'final.zip')
            self.assertEqual({k:p.read_bytes() for k,p in teacher_inputs.items()},
                             {k:p.read_bytes() for k,p in adapt_inputs.items()})
            encoder=adapt_dir/'history_encoder.pt';torch.save(HistoryEncoder().state_dict(),encoder)
            args=['evaluate_rma','--teacher',str(checkpoint),'--encoder',str(encoder)]
            with patch.object(sys,'argv',args),patch('training.evaluate_rma.evaluate',return_value={}) as run:
                evaluate_rma_main()
            self.assertEqual(run.call_args.args[1],'walk')
            self.assertTrue(run.call_args.kwargs['sensor_noise'] and run.call_args.kwargs['sensor_timing'])
            self.assertTrue(run.call_args.kwargs['servo_envelope'])
            self.assertEqual(run.call_args.kwargs['walk_reward'],'tracking_v2')
            wrong=root/'wrong.zip';wrong.write_bytes(b'wrong teacher')
            args=['evaluate_rma','--teacher',str(wrong),'--encoder',str(encoder)]
            with patch.object(sys,'argv',args),self.assertRaises(SystemExit):
                evaluate_rma_main()

    def test_student_policy_evaluation_resets_history_between_episodes(self):
        env=DummyVecEnv([lambda:PrivilegedEnv()])
        try:
            teacher=make_teacher(env,7)
            student=RmaPolicy(teacher,HistoryEncoder())
            report=evaluate(student,'stand',episodes=2,seed=5,horizon=10)
            self.assertEqual([x['steps'] for x in report['episodes']],[10,10])
            self.assertTrue(all(x['observation_valid'] for x in report['episodes']))
            self.assertEqual(student.history.valid,10)
            self.assertEqual(teacher.num_timesteps,0)
        finally:env.close()
