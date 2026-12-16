# PPO runtime

This directory contains the GPU-oriented PPO runtime bundled with
Unitree-A1-parkour. It provides actor-critic networks, rollout storage, estimators,
depth encoders, and on-policy training runners used by the simulation package.

Install it from the repository root:

```bash
python -m pip install --editable ./rsl_rl
```

The package is derived from
[leggedrobotics/rsl_rl](https://github.com/leggedrobotics/rsl_rl), originally
maintained by Nikita Rudin at the Robotic Systems Lab, ETH Zurich, with NVIDIA
contributions. It retains the upstream BSD-3-Clause license and copyright
headers. See [LICENSE](LICENSE) and `licenses/dependencies/` before
redistributing it.
