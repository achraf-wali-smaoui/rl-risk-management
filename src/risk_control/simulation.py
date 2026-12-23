"""A discrete risk-control simulation, not a trading execution engine."""

import random


def transition(rng, state, action):
    if state not in (0, 1) or action not in (0, 1):
        raise ValueError("state and action must be binary")
    volatility = (0.02, 0.08)[state]
    size = (0.25, 1.0)[action]
    shock = rng.gauss(0.012, volatility)
    reward = size * shock - 0.5 * (size * volatility) ** 2
    next_state = state if rng.random() < 0.8 else 1 - state
    return next_state, reward


def train(seed=11, episodes=500, steps=40, rate=0.05, discount=0.9, epsilon=0.15):
    if episodes < 1 or steps < 1 or not 0 < rate <= 1 or not 0 <= discount < 1 or not 0 <= epsilon <= 1:
        raise ValueError("invalid training parameters")
    rng = random.Random(seed)
    q = [[0.0, 0.0] for _ in range(2)]
    for _ in range(episodes):
        state = rng.randrange(2)
        for _ in range(steps):
            action = rng.randrange(2) if rng.random() < epsilon else max(range(2), key=lambda a: q[state][a])
            nxt, reward = transition(rng, state, action)
            q[state][action] += rate * (reward + discount * max(q[nxt]) - q[state][action])
            state = nxt
    return q


def rollout(q, seed=23, steps=1000):
    rng = random.Random(seed)
    state = 0
    rewards = []
    for _ in range(steps):
        action = max(range(2), key=lambda a: q[state][a])
        state, reward = transition(rng, state, action)
        rewards.append(reward)
    return sum(rewards), len(rewards)
