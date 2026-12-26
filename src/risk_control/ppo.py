"""Gymnasium adapter and optional PPO training for the synthetic environment."""

import random

import gymnasium as gym
from gymnasium import spaces

from .simulation import transition


class RiskEnv(gym.Env):
    """Expose the two-regime simulator with a fixed episode time limit."""
    def __init__(self, steps=100):
        if steps < 1:
            raise ValueError("steps must be positive")
        self.steps = steps
        self.observation_space = spaces.Discrete(2)
        self.action_space = spaces.Discrete(2)
        self.state = 0
        self.count = 0
        self.rng = random.Random()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(int(seed))
        self.state = self.rng.randrange(2)
        self.count = 0
        return self.state, {}

    def step(self, action):
        if self.count >= self.steps:
            raise RuntimeError("reset required after episode end")
        if not self.action_space.contains(action):
            raise ValueError("invalid action")
        self.state, reward = transition(self.rng, self.state, int(action))
        self.count += 1
        # The time limit cuts off the rollout; there is no terminal state.
        return self.state, reward, False, self.count >= self.steps, {}


def train_ppo(seed=11, total_timesteps=2048):
    from stable_baselines3 import PPO

    if total_timesteps < 1:
        raise ValueError("total_timesteps must be positive")
    env = RiskEnv()
    model = PPO("MlpPolicy", env, seed=seed, n_steps=128, batch_size=64, verbose=0)
    model.learn(total_timesteps=total_timesteps)
    return model
