import unittest
from risk_control.ppo import RiskEnv, train_ppo


class PPOTest(unittest.TestCase):
    def test_seed_and_truncation(self):
        a, b = RiskEnv(steps=1), RiskEnv(steps=1)
        self.assertEqual(a.reset(seed=4), b.reset(seed=4))
        self.assertEqual(a.step(0), b.step(0))
        with self.assertRaises(RuntimeError):
            a.step(0)

    def test_training_and_inference(self):
        model = train_ppo(seed=7, total_timesteps=128)
        action, _ = model.predict(0, deterministic=True)
        self.assertIn(int(action), (0, 1))
