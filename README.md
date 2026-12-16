# Unitree-A1-parkour

Unitree-A1-parkour is a research toolkit for training vision-assisted locomotion
policies on procedurally generated obstacle courses. It combines massively
parallel simulation in NVIDIA Isaac Gym with a PPO training pipeline and a
teacher-to-student workflow for depth-based control.

## What is included

- A1 locomotion environments for hurdles, gaps, steps, slopes, and mixed terrain
- privileged-observation teacher training
- depth-camera policy distillation
- evaluation, playback, video capture, and TorchScript export utilities
- optional Weights & Biases logging
- an optional Modal launcher for remote GPU jobs

## Repository layout

```text
.
├── legged_gym/                  simulation environments and command-line tools
│   └── legged_gym/
│       ├── envs/                robot and training configurations
│       ├── scripts/             train, play, evaluate, record, and export
│       └── utils/               terrain, registry, logging, and viewer helpers
├── rsl_rl/                      bundled PPO implementation
├── modal_train.py               optional cloud training workflow
└── install.sh                   local environment bootstrapper
```

## Requirements

- Linux
- an NVIDIA GPU and compatible driver
- Conda
- NVIDIA Isaac Gym Preview 4 (downloaded separately under NVIDIA's terms)

The reference environment uses Python 3.8, PyTorch 1.10.0, and CUDA 11.3.
Isaac Gym is not redistributed in this repository.

## Installation

Download and extract Isaac Gym, then point `ISAACGYM_ROOT` to its top-level
directory:

```bash
export ISAACGYM_ROOT=/absolute/path/to/isaacgym
./install.sh
conda activate unitree-a1-parkour
```

To choose another Conda environment name, pass it as the first argument:

```bash
./install.sh my-locomotion-env
```

## Training

Run commands from the repository root. Each run is written to
`legged_gym/logs/unitree-a1-parkour/<run-id>/` by default.

Train the terrain-aware teacher policy:

```bash
python legged_gym/legged_gym/scripts/train.py \
  --exptid 001-00-teacher \
  --device cuda:0
```

Train the depth-based student from a teacher checkpoint:

```bash
python legged_gym/legged_gym/scripts/train.py \
  --exptid 002-00-depth \
  --device cuda:0 \
  --resume \
  --resumeid 001-00-teacher \
  --delay \
  --use_camera
```

Use `--max_iterations` to override the configured training duration and
`--no_wandb` to disable online experiment tracking.

## Evaluation and playback

Play a teacher checkpoint:

```bash
python legged_gym/legged_gym/scripts/play.py \
  --exptid 001-00 \
  --device cuda:0
```

Play a depth policy:

```bash
python legged_gym/legged_gym/scripts/play.py \
  --exptid 002-00 \
  --device cuda:0 \
  --delay \
  --use_camera
```

Record a headless policy rollout:

```bash
python legged_gym/legged_gym/scripts/record_video.py \
  --exptid 001-00 \
  --checkpoint 15000 \
  --device cuda:0 \
  --headless \
  --video_path preview.mp4
```

Export deployment artifacts:

```bash
python legged_gym/legged_gym/scripts/save_jit.py \
  --exptid 002-00 \
  --checkpoint 5000
```

The playback viewer supports `Alt + left-drag` to move, `[` and `]` to switch
robots, `Space` to pause, and `F` to toggle the follow camera.

## Common options

| Option | Purpose |
| --- | --- |
| `--exptid` | Run identifier or unique run-prefix |
| `--checkpoint` | Checkpoint number; `-1` selects the latest |
| `--device` | Simulation and learning device, such as `cuda:0` |
| `--num_envs` | Override the number of parallel environments |
| `--seed` | Override the random seed |
| `--proj_name` | Select the directory below `legged_gym/logs` |
| `--resume --resumeid ID` | Initialize from another run |
| `--use_camera` | Enable depth-camera observations |
| `--web` | Use the browser-based viewer |

## License and provenance

This repository is a modified derivative distributed for non-commercial use
under the root [CC BY-NC 4.0 license](LICENSE). The simulation and reinforcement
learning subpackages include BSD-3-Clause components, and robot assets carry
their own licenses. Keep all license and copyright notices when redistributing
the project. See [NOTICE.md](NOTICE.md) and the `licenses/` directories for the
complete provenance and dependency notices.

The locomotion approach implemented here derives from *Extreme Parkour with
Legged Robots*:

```bibtex
@article{cheng2023parkour,
  title   = {Extreme Parkour with Legged Robots},
  author  = {Cheng, Xuxin and Shi, Kexin and Agarwal, Ananye and Pathak, Deepak},
  journal = {arXiv preprint arXiv:2309.14341},
  year    = {2023}
}
```

Upstream foundations include
[legged_gym](https://github.com/leggedrobotics/legged_gym),
[rsl_rl](https://github.com/leggedrobotics/rsl_rl), and
[skrl](https://github.com/Toni-SM/skrl).
