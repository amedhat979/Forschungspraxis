#!/usr/bin/env python3
"""Evaluate reference and frozen-estimator rolling height memories in one rollout."""

import math
from pathlib import Path

import isaacgym  # noqa: F401 - must precede torch in this repository.

from legged_gym.envs import *  # noqa: F401,F403 - register tasks.
from legged_gym.paired_height_memory_evaluator import PairedHeightMemoryEvaluator
from legged_gym.utils import get_args, task_registry


def evaluate(args):
    if not args.paired_height_eval:
        raise ValueError("Pass --paired_height_eval to explicitly enable this evaluation")
    if not args.paired_height_eval_dir:
        raise ValueError("Pass a fresh --paired_height_eval_dir")
    if not args.paired_height_eval_checkpoint:
        raise ValueError("Pass --paired_height_eval_checkpoint")
    if not args.resume_name or not args.checkpoint_model:
        raise ValueError("Pass the existing --resume_name and --checkpoint_model")
    if not args.paired_height_eval_duration or args.paired_height_eval_duration <= 0.0:
        raise ValueError("--paired_height_eval_duration must be positive")
    if not 0.0 <= args.paired_height_eval_stop_probability <= 1.0:
        raise ValueError("--paired_height_eval_stop_probability must be in [0,1]")
    if args.seed is None:
        raise ValueError("Pass an explicit --seed for a reproducible fresh rollout")

    output_dir = Path(args.paired_height_eval_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Evaluation directory is not empty: {output_dir}")

    args.resume = True
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.height_memory.debug = False
    env_cfg.commands.resampling_time = args.paired_height_eval_command_resampling_time
    if env_cfg.commands.resampling_time <= 0.0:
        raise ValueError("Command resampling time must be positive")
    if getattr(env_cfg, "terrain", None) is not None:
        max_valid_level = max(0, int(env_cfg.terrain.num_rows) - 1)
        if env_cfg.terrain.max_init_terrain_level > max_valid_level:
            print(
                "[paired_height_eval] clamping max_init_terrain_level from "
                f"{env_cfg.terrain.max_init_terrain_level} to {max_valid_level}"
            )
            env_cfg.terrain.max_init_terrain_level = max_valid_level
    if getattr(env_cfg, "camera", None) is not None and env_cfg.camera.world_model:
        env_cfg.camera.update_wm = False
        env_cfg.camera.load_world_model_policy = True
        env_cfg.camera.load_world_model_policy_file = (
            args.load_world_model_path or args.resume_name
        )

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    env.paired_height_eval_stop_probability = args.paired_height_eval_stop_probability

    # The policy runner performs env.reset() internally. Construct it before the
    # evaluator so its zero-action bootstrap cannot enter the estimator stream.
    train_cfg.runner.resume = True
    runner, _ = task_registry.make_alg_runner(
        env=env,
        name=args.task,
        args=args,
        train_cfg=train_cfg,
        log_root=None,
    )
    policy, _ = runner.get_inference_policy(device=env.device)
    obs_dict = env.get_observations()

    # Attach after all bootstrap work, matching collection and offline evaluation.
    settings = {
        "task": args.task,
        "algorithm": args.algo,
        "policy_run": str(Path(args.resume_name).resolve()),
        "policy_checkpoint": args.checkpoint_model,
        "world_model_run": str(
            Path(args.load_world_model_path or args.resume_name).resolve()
        ),
        "num_envs": int(env.num_envs),
        "control_dt_s": float(env.dt),
        "requested_duration_s": float(args.paired_height_eval_duration),
        "command_resampling_time_s": float(env_cfg.commands.resampling_time),
        "stop_probability": float(args.paired_height_eval_stop_probability),
        "headless": bool(args.headless),
        "sim_device": str(env.device),
        "bootstrap_step_excluded": True,
    }
    evaluator = PairedHeightMemoryEvaluator(
        env=env,
        checkpoint_path=args.paired_height_eval_checkpoint,
        output_dir=output_dir,
        velocity_source=args.paired_height_eval_source,
        seed=args.seed,
        settings=settings,
        identity_tolerance=args.paired_height_eval_identity_tolerance,
        mechanism_trace_env_id=args.paired_height_eval_trace_env_id,
    )
    env.paired_height_memory_evaluator = evaluator

    duration_steps = args.paired_height_eval_duration / float(env.dt)
    nearest_step = round(duration_steps)
    if math.isclose(duration_steps, nearest_step, rel_tol=1e-6, abs_tol=1e-9):
        control_steps = int(nearest_step)
    else:
        control_steps = int(math.ceil(duration_steps))
    print(
        f"[paired_height_eval] running {control_steps} control steps, "
        f"{env.num_envs} envs, source={args.paired_height_eval_source}"
    )
    for _ in range(control_steps):
        actions = policy(obs_dict)
        obs_dict, _, _, _ = env.step(actions.detach())
    return evaluator.close()


if __name__ == "__main__":
    evaluate(get_args())
