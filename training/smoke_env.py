"""Simulation-only random rollout and benchmark; no optimizer or PPO."""
import argparse
import time
import numpy as np
from simulation.snoop_env import SnoopEnv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--envs',type=int,default=1)
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--sensor-noise',action='store_true')
    p.add_argument('--sensor-timing',action='store_true')
    p.add_argument('--servo-envelope',action='store_true')
    args=p.parse_args()
    if not 1<=args.envs<=32 or not 1<=args.steps<=100000:
        p.error('envs 1..32, steps 1..100000')
    rng=np.random.default_rng(args.seed)
    envs=[SnoopEnv(task='stand',randomize=True,sensor_noise=args.sensor_noise,
                   sensor_timing=args.sensor_timing,servo_envelope=args.servo_envelope)
          for _ in range(args.envs)]
    for i,e in enumerate(envs): e.reset(seed=args.seed+i)
    t=time.perf_counter(); episodes=falls=0
    for _ in range(args.steps):
        for e in envs:
            _,_,terminated,truncated,_=e.step(rng.uniform(-.1,.1,12).astype(np.float32))
            if terminated or truncated:
                episodes+=1; falls+=int(terminated); e.reset()
    elapsed=time.perf_counter()-t
    print(f'envs={args.envs} control_steps={args.steps*args.envs} seconds={elapsed:.3f} '
          f'steps_per_s={args.steps*args.envs/elapsed:.1f} episodes={episodes} falls={falls}')
    for e in envs:e.close()


if __name__ == '__main__':main()
