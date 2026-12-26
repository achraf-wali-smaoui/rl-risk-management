import unittest
from importlib.util import find_spec

HAS_PPO = all(find_spec(name) is not None for name in ("gymnasium", "stable_baselines3"))
if HAS_PPO:
    from risk_control.ppo import RiskEnv, train_ppo


@unittest.skipUnless(HAS_PPO, 'install the "ppo" extra')
class PPOTest(unittest.TestCase):
    def test_seed_and_truncation(self):
        a, b = RiskEnv(steps=1), RiskEnv(steps=1)
        self.assertEqual(a.reset(seed=4), b.reset(seed=4))
        step = a.step(0)
        self.assertEqual(step, b.step(0))
        self.assertEqual(step[2:4], (False, True))
        with self.assertRaises(RuntimeError):
            a.step(0)

    def test_training_and_inference(self):
        model = train_ppo(seed=7, total_timesteps=128)
        action, _ = model.predict(0, deterministic=True)
        self.assertIn(int(action), (0, 1))
