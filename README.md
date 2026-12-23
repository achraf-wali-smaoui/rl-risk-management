# RL risk management

A reproducible tabular Q-learning example for choosing between two exposure levels in a synthetic two-regime environment. An optional Gymnasium adapter also supports Stable-Baselines3 PPO. Neither is a financial trading strategy, broker connection or safety guarantee.

```text
simulated state → tabular action → simulated reward → Q update
```

Install with `python -m pip install .`. Run `python examples/demo.py` and `python -m unittest discover -s tests`. The example evaluates on a different random seed from training; the state transition and reward model remain synthetic. A single rollout does not establish generalization.

Reference: [Watkins and Dayan, Q-learning](https://link.springer.com/article/10.1007/BF00992698).

For the optional PPO example, install `python -m pip install ".[ppo]"`, then run `python examples/ppo_demo.py`. This adds a neural policy but does not establish a performance advantage over tabular Q-learning.
