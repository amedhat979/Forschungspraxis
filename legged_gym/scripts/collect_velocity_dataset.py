#!/usr/bin/env python3
"""Run an existing MGDP policy while collecting synchronized velocity data."""

import isaacgym  # noqa: F401 - Isaac Gym must be imported before torch in this stack.

from legged_gym.envs import *  # noqa: F401,F403 - registers configured tasks.
from legged_gym.utils import get_args, task_registry


def collect(args):
    if not args.velocity_dataset:
        raise ValueError("Pass --velocity_dataset to explicitly enable dataset writes")
    if not args.resume_name:
        raise ValueError("Pass the existing run directory with --resume_name")
    if not args.checkpoint_model:
        raise ValueError("Pass the existing checkpoint filename with --checkpoint_model")

    # The existing runner uses resume_name for both policy and (where configured)
    # world-model loading. No checkpoint or policy settings are synthesized here.
    args.resume = True
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    # Dataset collection does not need the legacy height-memory diagnostic dump.
    # Disabling that observer avoids accumulating and writing an unrelated debug
    # artifact; the perception and rolling-memory updates themselves remain active.
    if getattr(env_cfg, "height_memory", None) is not None:
        env_cfg.height_memory.debug = False
    if getattr(env_cfg, "terrain", None) is not None:
        max_valid_level = max(0, int(env_cfg.terrain.num_rows) - 1)
        if env_cfg.terrain.max_init_terrain_level > max_valid_level:
            print(
                "[velocity_dataset] clamping max_init_terrain_level from "
                f"{env_cfg.terrain.max_init_terrain_level} to {max_valid_level} "
                "for the configured terrain row count"
            )
            env_cfg.terrain.max_init_terrain_level = max_valid_level
    if getattr(env_cfg, "camera", None) is not None and getattr(
        env_cfg.camera, "world_model", False
    ):
        env_cfg.camera.update_wm = False
        env_cfg.camera.load_world_model_policy = True
        env_cfg.camera.load_world_model_policy_file = (
            args.load_world_model_path or args.resume_name
        )
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    logger = env.velocity_dataset_logger
    if logger is None:
        raise RuntimeError("Velocity dataset logger was not enabled on the environment")

    try:
        obs_dict = env.reset()
        train_cfg.runner.resume = True
        runner, _ = task_registry.make_alg_runner(
            env=env,
            name=args.task,
            args=args,
            train_cfg=train_cfg,
            log_root=None,
        )
        policy, _ = runner.get_inference_policy(device=env.device)

        while not logger.finished:
            actions = policy(obs_dict)
            obs_dict, _, _, _ = env.step(actions.detach())
    except BaseException:
        logger.abort()
        raise
    else:
        logger.close()


if __name__ == "__main__":
    collect(get_args())
