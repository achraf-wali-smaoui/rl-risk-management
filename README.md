# RL risk management

Choose between low and high exposure in a simulator with two volatility regimes. Both Q-learning and PPO use the same transition function: exposure scales a random shock and incurs a penalty that grows with volatility and exposure. Actions do not affect the next regime.

```text
simulated state → tabular action → simulated reward → Q update
```

```sh
python -m pip install .
python examples/demo.py
python -m unittest discover -s tests
```

The tabular example trains on seed 11 and reports a total simulated reward of about 10.20 over 1,000 steps on seed 23. This is a reproducibility example, not a financial backtest.

For PPO, install `python -m pip install ".[ppo]"`, then run `python examples/ppo_demo.py`. The Gymnasium adapter marks its time limit as truncation, not termination. The example trains for 256 steps and evaluates one 100-step episode on a separate seed. The two examples use different training and evaluation budgets, so their scores do not compare the algorithms.

Background: [Watkins and Dayan on Q-learning](https://doi.org/10.1007/BF00992698) and [Schulman et al. on PPO](https://arxiv.org/abs/1707.06347).
