"""Render still frames of a trusted policy for visual review; no learning."""
import argparse
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image,ImageDraw
from stable_baselines3 import PPO
from simulation.snoop_env import SnoopEnv
from simulation.trot_residual import TrotOmni, TrotOmniCorrected, TrotOmniFootspace
from training.evaluate_omni import SCENARIOS
from training.run_inputs import checkpoint_config, checkpoint_inputs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--scenarios',nargs='+',choices=list(SCENARIOS),default=['forward','slow_left','gentle_turn_right'])
    p.add_argument('--seed',type=int,default=1000)
    p.add_argument('--steps',type=int,default=160)
    p.add_argument('--output',type=Path,required=True,help='new PNG file')
    a=p.parse_args()
    if a.steps<4:p.error('steps must be at least 4')
    if a.output.exists():p.error('output already exists')
    cfg=checkpoint_config(a.checkpoint);controller=cfg.get('controller')
    classes={'trot-omni':TrotOmni,'trot-omni-v2':TrotOmniCorrected,'trot-omni-v3':TrotOmniFootspace}
    if controller not in classes:p.error('expected an omni checkpoint')
    inputs,changed=checkpoint_inputs(a.checkpoint)
    model=PPO.load(a.checkpoint,device='cpu')
    width,height=480,360
    sheet=Image.new('RGB',(width*4,(height+28)*len(a.scenarios)),(245,245,245));draw=ImageDraw.Draw(sheet)
    for row,name in enumerate(a.scenarios):
        env=classes[controller](SnoopEnv(task='trot',horizon=a.steps,servo_envelope=cfg.get('servo_envelope',False),
              sensor_noise=cfg.get('sensor_noise',False),sensor_timing=cfg.get('sensor_timing',False),
              timing_profile=cfg.get('timing_profile','legacy'),
              workspace_guard=cfg.get('workspace_guard',False),
              max_step_ticks=cfg.get('max_step_ticks'),
              action_delay_ms=cfg.get('action_delay_ms',0.),
              action_delay_jitter_ms=cfg.get('action_delay_jitter_ms',0.),
              imu_average=cfg.get('imu_average',False),walk_reward=cfg.get('walk_reward','tracking_v2'),**(inputs or {})),stage='omni')
        renderer=None
        try:
            obs,_=env.reset(seed=a.seed);env.target_command=np.array(SCENARIOS[name]);env.next_command_step=a.steps+1
            base=env.unwrapped
            # Viewer-only lighting; it does not change masses or dynamics.
            base.model.vis.headlight.ambient[:]=[.65,.65,.65]
            base.model.vis.headlight.diffuse[:]=[.8,.8,.8]
            renderer=mujoco.Renderer(base.model,height=height,width=width)
            camera=mujoco.MjvCamera();camera.type=mujoco.mjtCamera.mjCAMERA_FREE
            camera.distance=.42;camera.azimuth=135;camera.elevation=-22
            # Avoid sampling exactly the same gait phase at every frame.
            capture=set(np.clip(np.rint(a.steps*np.array([.24,.48,.72,.96])).astype(int),1,a.steps));col=0
            for i in range(a.steps):
                action,_=model.predict(obs,deterministic=True);obs,_,terminated,truncated,_=env.step(action)
                if i+1 in capture or terminated:
                    camera.lookat[:]=base.data.qpos[:3];renderer.update_scene(base.data,camera=camera)
                    sheet.paste(Image.fromarray(renderer.render()),(col*width,row*(height+28)+28))
                    draw.text((col*width+8,row*(height+28)+7),f'{name}  t={(i+1)*.05:.1f} s',fill=(0,0,0));col+=1
                if terminated or truncated:break
        finally:
            if renderer is not None:renderer.close()
            env.close()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('xb') as f:sheet.save(f,format='PNG')
    print(f'Image: {a.output}; changed_runtime_code={changed}')


if __name__=='__main__':main()
