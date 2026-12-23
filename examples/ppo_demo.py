from risk_control.ppo import RiskEnv, train_ppo
import torch

torch.set_num_threads(1)

model = train_ppo(total_timesteps=256)
env = RiskEnv(steps=100)
observation, _ = env.reset(seed=97)
total = 0.0
for _ in range(100):
    action, _ = model.predict(observation, deterministic=True)
    observation, reward, terminated, truncated, _ = env.step(int(action))
    total += reward
    if terminated or truncated:
        break
print(f"synthetic PPO reward on seed 97: {total:.4f}")
