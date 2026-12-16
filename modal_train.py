import json
import os
import pathlib
import subprocess
import time
import urllib.request

import modal


APP_NAME = "unitree-a1-parkour"
REMOTE_ROOT = pathlib.Path("/root/unitree-a1-parkour")
REMOTE_ISAACGYM = pathlib.Path("/root/isaacgym")
LOG_MOUNT = REMOTE_ROOT / "legged_gym" / "logs"
RUN_NAMESPACE = "unitree-a1-parkour"
LOCAL_ISAACGYM = pathlib.Path(
    os.environ.get("ISAACGYM_ROOT", pathlib.Path.home() / "isaacgym")
)

app = modal.App(APP_NAME)
training_volume = modal.Volume.from_name("unitree-a1-parkour-training", create_if_missing=True)

image = (
    modal.Image.from_registry(
        "nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04",
        add_python="3.10",
        setup_dockerfile_commands=[
            "ENV DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC",
            "RUN apt-get update && apt-get install -y "
            "python3 python3-dev python3-pip && rm -rf /var/lib/apt/lists/*"
        ],
    )
    .entrypoint([])
    .apt_install(
        "build-essential",
        "ffmpeg",
        "libgl1",
        "libglib2.0-0",
        "libvulkan1",
        "libx11-6",
        "libxcursor1",
        "libxi6",
        "libxinerama1",
        "libxrandr2",
        "libxxf86vm1",
        "vulkan-tools",
    )
    .run_commands(
        "/usr/bin/python3 -m pip install --upgrade 'pip==24.2' 'setuptools==59.5.0' 'wheel==0.44.0'",
        "/usr/bin/python3 -m pip install --timeout 1000 --retries 20 "
        "'torch==1.10.0+cu113' 'torchvision==0.11.1+cu113' 'torchaudio==0.10.0+cu113' "
        "--extra-index-url https://download.pytorch.org/whl/cu113",
        "/usr/bin/python3 -m pip install --timeout 600 --retries 20 "
        "'numpy==1.23.5' 'scipy==1.10.1' 'pyyaml<7' pillow imageio ninja "
        "'matplotlib<3.8' 'tensorboard<2.15' pydelatin 'wandb<0.25' tqdm "
        "'opencv-python-headless<5' ipdb pyfqmr 'flask<3.1'",
    )
    .add_local_dir(
        str(LOCAL_ISAACGYM / "python"),
        str(REMOTE_ISAACGYM / "python"),
        copy=True,
        ignore=["**/__pycache__", "examples", "rlgpu", "docs"],
    )
    .add_local_dir(
        "rsl_rl",
        str(REMOTE_ROOT / "rsl_rl"),
        copy=True,
        ignore=["**/__pycache__", "**/*.egg-info"],
    )
    .add_local_dir(
        "legged_gym",
        str(REMOTE_ROOT / "legged_gym"),
        copy=True,
        ignore=["**/__pycache__", "**/*.egg-info", "logs"],
    )
    .run_commands(
        f"cd {REMOTE_ISAACGYM / 'python'} && /usr/bin/python3 -m pip install -e . --no-deps",
        f"cd {REMOTE_ROOT / 'rsl_rl'} && /usr/bin/python3 -m pip install -e . --no-deps",
        f"cd {REMOTE_ROOT / 'legged_gym'} && /usr/bin/python3 -m pip install -e . --no-deps",
    )
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "PYTORCH_JIT": "0",
            "WANDB_PROJECT": "unitree-a1-parkour",
        }
    )
)


def run_command(command, env=None):
    print("+", " ".join(command), flush=True)
    started = time.monotonic()
    subprocess.run(command, cwd=REMOTE_ROOT, check=True, env=env)
    elapsed = time.monotonic() - started
    print(f"Completed in {elapsed:.1f} seconds", flush=True)
    return elapsed


def train_command(experiment_id, iterations, wandb_enabled, extra_args=None):
    command = [
        "/usr/bin/python3",
        "legged_gym/legged_gym/scripts/train.py",
        "--exptid",
        experiment_id,
        "--device",
        "cuda:0",
        "--headless",
        "--max_iterations",
        str(iterations),
        "--proj_name",
        RUN_NAMESPACE,
    ]
    if not wandb_enabled:
        command.append("--no_wandb")
    if extra_args:
        command.extend(extra_args)
    return command


def ensure_new_run(experiment_id):
    run_path = LOG_MOUNT / RUN_NAMESPACE / experiment_id
    if run_path.exists() and any(run_path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing run: {run_path}")


def install_nvidia_vulkan():
    driver_version = "580.95.05"
    driver_root = pathlib.Path("/tmp/nvidia-driver")
    installer = pathlib.Path(f"/tmp/NVIDIA-Linux-x86_64-{driver_version}.run")
    urllib.request.urlretrieve(
        f"https://us.download.nvidia.com/XFree86/Linux-x86_64/{driver_version}/"
        f"NVIDIA-Linux-x86_64-{driver_version}.run",
        installer,
    )
    run_command(["sh", str(installer), "--extract-only", "--target", str(driver_root)])

    egl_library = next(driver_root.glob(f"libEGL_nvidia.so.{driver_version}"))
    icd_path = driver_root / "nvidia_icd.json"
    icd_path.write_text(
        json.dumps(
            {
                "file_format_version": "1.0.0",
                "ICD": {"library_path": str(egl_library), "api_version": "1.3.280"},
            }
        )
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{driver_root}:{env.get('LD_LIBRARY_PATH', '')}"
    env["VK_ICD_FILENAMES"] = str(icd_path)
    result = subprocess.run(
        ["vulkaninfo"],
        cwd=REMOTE_ROOT,
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    diagnostic_lines = [
        line
        for line in (result.stdout + result.stderr).splitlines()
        if "GPU id" in line or "deviceName" in line or "ERROR" in line
    ]
    print("\n".join(diagnostic_lines[-30:]), flush=True)
    result.check_returncode()
    return env


def record_command(experiment_id, checkpoint, filename, use_camera=False, seconds=20):
    output_path = LOG_MOUNT / RUN_NAMESPACE / experiment_id / filename
    command = [
        "/usr/bin/python3",
        "legged_gym/legged_gym/scripts/record_video.py",
        "--exptid",
        experiment_id,
        "--checkpoint",
        str(checkpoint),
        "--device",
        "cuda:0",
        "--headless",
        "--video_path",
        str(output_path),
        "--video_seconds",
        str(seconds),
        "--video_fps",
        "50",
        "--proj_name",
        RUN_NAMESPACE,
    ]
    if use_camera:
        command.extend(["--delay", "--use_camera"])
    return command


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=16,
    memory=32768,
    timeout=24 * 60 * 60,
    volumes={LOG_MOUNT: training_volume},
)
def benchmark_a100(iterations=100, experiment_id="modal-a100-benchmark"):
    run_command(["nvidia-smi"])
    elapsed = run_command(train_command(experiment_id, iterations, False))
    training_volume.commit()
    return {"experiment_id": experiment_id, "iterations": iterations, "elapsed_seconds": elapsed}


@app.function(
    image=image,
    gpu="L40S",
    cpu=16,
    memory=49152,
    timeout=24 * 60 * 60,
    volumes={LOG_MOUNT: training_volume},
)
def smoke_vision_and_video(base_id, vision_id="modal-vision-smoke"):
    run_command(["nvidia-smi"])
    graphics_env = install_nvidia_vulkan()
    run_command(record_command(base_id, 1, "base-preview.mp4", seconds=2), env=graphics_env)
    run_command(
        train_command(
            vision_id,
            1,
            False,
            ["--resume", "--resumeid", base_id, "--delay", "--use_camera"],
        ),
        env=graphics_env,
    )
    run_command(
        record_command(vision_id, 1, "vision-preview.mp4", use_camera=True, seconds=2),
        env=graphics_env,
    )
    training_volume.commit()
    return {"base_id": base_id, "vision_id": vision_id}


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=16,
    memory=32768,
    timeout=24 * 60 * 60,
    volumes={LOG_MOUNT: training_volume},
    secrets=[modal.Secret.from_name("unitree-a1-parkour-wandb")],
)
def train_base(base_id, vision_id, base_iterations=15000, vision_iterations=5000):
    run_command(["nvidia-smi"])
    ensure_new_run(base_id)
    elapsed = run_command(train_command(base_id, base_iterations, True))
    training_volume.commit()
    call = train_vision.spawn(base_id, vision_id, base_iterations, vision_iterations)
    print(f"Started L40S vision stage: {call.object_id}", flush=True)
    return {"base_id": base_id, "elapsed_seconds": elapsed, "vision_call_id": call.object_id}


@app.function(
    image=image,
    gpu="L40S",
    cpu=16,
    memory=49152,
    timeout=24 * 60 * 60,
    volumes={LOG_MOUNT: training_volume},
    secrets=[modal.Secret.from_name("unitree-a1-parkour-wandb")],
)
def train_vision(base_id, vision_id, base_checkpoint=15000, vision_iterations=5000):
    run_command(["nvidia-smi"])
    ensure_new_run(vision_id)
    graphics_env = install_nvidia_vulkan()
    run_command(record_command(base_id, base_checkpoint, "base-final.mp4"), env=graphics_env)
    elapsed = run_command(
        train_command(
            vision_id,
            vision_iterations,
            True,
            ["--resume", "--resumeid", base_id, "--delay", "--use_camera"],
        ),
        env=graphics_env,
    )
    run_command(
        record_command(vision_id, vision_iterations, "vision-final.mp4", use_camera=True),
        env=graphics_env,
    )
    training_volume.commit()
    return {"base_id": base_id, "vision_id": vision_id, "elapsed_seconds": elapsed}


@app.local_entrypoint()
def launch_full(
    base_id="260823-a100-base",
    vision_id="260823-l40s-vision",
    base_iterations=15000,
    vision_iterations=5000,
):
    call = train_base.spawn(base_id, vision_id, base_iterations, vision_iterations)
    print(f"Started A100 base training: {call.object_id}")
    print(f"Base run: {base_id}")
    print(f"Vision run: {vision_id}")
