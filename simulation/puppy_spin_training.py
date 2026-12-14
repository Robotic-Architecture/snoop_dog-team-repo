"""Simulation-only spin curriculum and contact-friction randomization."""
import gymnasium as gym

from simulation.puppy_turn_reference import PuppyTurnReference


class PuppySpinTraining(PuppyTurnReference):
    def choose_command(self):
        super().choose_command()
        if self.fixed_command is None and self.command_mode == 'mixed':
            rng = self.env.np_random
            if rng.random() < .3:
                self.target_command[:] = [0., 0., rng.choice((-1., 1.))*rng.uniform(.05, .15)]


class FrictionCurriculum(gym.Wrapper):
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        rng = self.unwrapped.np_random
        scale = 1. if rng.random() < .15 else float(rng.uniform(.35, 1.2))
        self.unwrapped.model.geom_friction[:, 0] *= scale
        return obs, dict(info, friction_curriculum_scale=scale)
