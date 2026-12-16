#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${1:-unitree-a1-parkour}"

if ! command -v conda >/dev/null 2>&1; then
    echo "Conda is required but was not found on PATH." >&2
    exit 1
fi

if [[ -z "${ISAACGYM_ROOT:-}" ]]; then
    echo "Set ISAACGYM_ROOT to the extracted NVIDIA Isaac Gym directory." >&2
    exit 1
fi

if [[ ! -d "${ISAACGYM_ROOT}/python" ]]; then
    echo "ISAACGYM_ROOT does not contain a python/ directory: ${ISAACGYM_ROOT}" >&2
    exit 1
fi

conda create --name "${ENV_NAME}" --yes python=3.8
eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME}"

python -m pip install \
    torch==1.10.0+cu113 \
    torchvision==0.11.1+cu113 \
    torchaudio==0.10.0+cu113 \
    --find-links https://download.pytorch.org/whl/cu113/torch_stable.html

python -m pip install --editable "${ISAACGYM_ROOT}/python"
python -m pip install --editable "${PROJECT_ROOT}/rsl_rl"
python -m pip install --editable "${PROJECT_ROOT}/legged_gym"
python -m pip install \
    "numpy<1.24" \
    pydelatin \
    wandb \
    tqdm \
    opencv-python \
    ipdb \
    pyfqmr \
    flask

echo "Unitree-A1-parkour is installed in Conda environment '${ENV_NAME}'."
echo "Activate it with: conda activate ${ENV_NAME}"
