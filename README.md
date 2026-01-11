# Distribution-Level Regularization (DLR) for Robust PPO in Autonomous Driving

This repository contains the implementation used in the paper:

**Distribution-Level Regularization for Robust Reinforcement Learning in Autonomous Driving under Faulty Observations and Actions**

The code evaluates a PPO baseline and a PPO+DLR agent under structured observation/action faults in two `highway-env` tasks:
- `highway`
- `intersection-v0`

## Files

### Highway
- `highway_baseline_continuous.py`
- `highway_baseline_discrete.py`
- `highway_dlr_continuous.py`
- `highway_dlr_discrete.py`

### Intersection
- `intersection_baseline_continuous.py`
- `intersection_baseline_discrete.py`
- `intersection_dlr_continuous.py`
- `intersection_dlr_discrete.py`

## Installation

```bash
pip install highway-env stable-baselines3 torch gymnasium numpy matplotlib

## License
This project is licensed under the MIT License. See the `LICENSE` file for details.
