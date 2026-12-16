import os

os.environ.setdefault("ISAACGYM_HEADLESS_GRAPHICS", "1")

from isaacgym import gymapi

import cv2
import numpy as np
import torch

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import LeggedRobot
from legged_gym.utils import get_args, task_registry


def configure_environment(env_cfg):
    env_cfg.env.num_envs = 1
    env_cfg.env.episode_length_s = 60
    env_cfg.commands.resampling_time = 60
    env_cfg.terrain.num_rows = 5
    env_cfg.terrain.num_cols = 5
    env_cfg.terrain.height = [0.02, 0.02]
    env_cfg.terrain.terrain_dict = {
        "smooth slope": 0.0,
        "rough slope up": 0.0,
        "rough slope down": 0.0,
        "rough stairs up": 0.0,
        "rough stairs down": 0.0,
        "discrete": 0.0,
        "stepping stones": 0.0,
        "gaps": 0.0,
        "smooth flat": 0.0,
        "pit": 0.0,
        "wall": 0.0,
        "platform": 0.0,
        "large stairs up": 0.0,
        "large stairs down": 0.0,
        "parkour": 0.2,
        "parkour_hurdle": 0.2,
        "parkour_flat": 0.0,
        "parkour_step": 0.2,
        "parkour_gap": 0.2,
        "demo": 0.2,
    }
    env_cfg.terrain.terrain_proportions = list(env_cfg.terrain.terrain_dict.values())
    env_cfg.terrain.curriculum = False
    env_cfg.terrain.max_difficulty = True
    env_cfg.depth.angle = [0, 1]
    env_cfg.noise.add_noise = True
    env_cfg.domain_rand.randomize_friction = True
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.randomize_base_mass = False
    env_cfg.domain_rand.randomize_base_com = False


def record(args):
    if not args.video_path:
        raise ValueError("--video_path is required")

    args.headless = True
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    configure_environment(env_cfg)

    env: LeggedRobot
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    obs = env.get_observations()

    camera_props = gymapi.CameraProperties()
    camera_props.width = 960
    camera_props.height = 540
    camera = env.gym.create_camera_sensor(env.envs[0], camera_props)

    log_path = os.path.join(LEGGED_GYM_ROOT_DIR, "logs", args.proj_name, args.exptid)
    train_cfg.runner.resume = True
    runner, _ = task_registry.make_alg_runner(
        log_root=log_path,
        env=env,
        name=args.task,
        args=args,
        train_cfg=train_cfg,
    )
    policy = runner.get_inference_policy(device=env.device)
    depth_encoder = runner.get_depth_encoder_inference_policy(device=env.device) if env.cfg.depth.use_camera else None

    output_path = os.path.abspath(args.video_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.video_fps,
        (camera_props.width, camera_props.height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {output_path}")

    infos = {"depth": env.depth_buffer.clone().to(runner.device)[:, -1] if runner.if_depth else None}
    frame_count = args.video_seconds * args.video_fps

    try:
        for _ in range(frame_count):
            with torch.no_grad():
                if depth_encoder is not None:
                    depth_latent = None
                    if infos["depth"] is not None:
                        obs_student = obs[:, :env.cfg.env.n_proprio].clone()
                        obs_student[:, 6:8] = 0
                        depth_latent_and_yaw = depth_encoder(infos["depth"], obs_student)
                        depth_latent = depth_latent_and_yaw[:, :-2]
                        obs[:, 6:8] = 1.5 * depth_latent_and_yaw[:, -2:]
                    actions = runner.alg.depth_actor(obs, hist_encoding=True, scandots_latent=depth_latent)
                else:
                    actions = policy(obs, hist_encoding=True, scandots_latent=None)

            obs, _, _, _, infos = env.step(actions.detach())
            root = env.root_states[0, :3].detach().cpu().numpy()
            camera_position = root + np.array([-2.5, 2.5, 1.2])
            camera_target = root + np.array([0.5, 0.0, 0.3])
            env.gym.set_camera_location(
                camera,
                env.envs[0],
                gymapi.Vec3(*camera_position),
                gymapi.Vec3(*camera_target),
            )
            env.gym.step_graphics(env.sim)
            env.gym.render_all_camera_sensors(env.sim)
            rgba = env.gym.get_camera_image(env.sim, env.envs[0], camera, gymapi.IMAGE_COLOR)
            frame = np.asarray(rgba).reshape(camera_props.height, camera_props.width, 4)
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR))
    finally:
        writer.release()

    print(f"Recorded {frame_count} frames to {output_path}")


if __name__ == "__main__":
    record(get_args())