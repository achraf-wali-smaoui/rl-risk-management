import unittest
from risk_control import rollout, train
from risk_control.simulation import transition
import random


class RiskTests(unittest.TestCase):
    def test_seed_reproducibility(self):
        self.assertEqual(train(7, 5), train(7, 5))
        self.assertEqual(rollout(train(7, 5), 2), rollout(train(7, 5), 2))

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            train(episodes=0)
        with self.assertRaises(ValueError):
            transition(random.Random(1), 3, 0)

    def test_action_table(self):
        q = train(episodes=3, steps=4)
        self.assertEqual([len(row) for row in q], [2, 2])
        self.assertEqual(rollout(q, steps=8)[1], 8)
