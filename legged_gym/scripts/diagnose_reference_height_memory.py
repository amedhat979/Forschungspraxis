#!/usr/bin/env python3
"""Run a fixed-forward diagnostic of the simulator-velocity height memory."""

import math
from pathlib import Path

import isaacgym  # noqa: F401 - must precede torch in this repository.
import torch

from legged_gym.envs import *  # noqa: F401,F403 - register tasks.
from legged_gym.reference_height_memory_diagnostic import (
    ReferenceHeightMemoryDiagnostic,
    analyze_reference_height_memory_rollout,
)
from legged_gym.utils import get_args, task_registry


def run(args):
    if not args.height_memory_diagnostic_dir:
        raise ValueError("Pass a fresh --height_memory_diagnostic_dir")
    if not args.height_memory_diagnostic_duration or args.height_memory_diagnostic_duration <= 0:
        raise ValueError("--height_memory_diagnostic_duration must be positive")
    if args.seed is None:
        raise ValueError("Pass an explicit --seed")
    if args.lin_vel_x is None or args.lin_vel_y is None or args.heading is None:
        raise ValueError("Pass fixed --lin_vel_x, --lin_vel_y, and --heading values")
    if not args.resume_name or not args.checkpoint_model:
        raise ValueError("Pass the existing --resume_name and --checkpoint_model")
    fixed_lin_vel_x = float(args.lin_vel_x)
    fixed_lin_vel_y = float(args.lin_vel_y)
    fixed_heading = float(args.heading)

    output_dir = Path(args.height_memory_diagnostic_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Diagnostic directory is not empty: {output_dir}")

    args.resume = True
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.height_memory.debug = False
    env_cfg.commands.curriculum = False
    env_cfg.commands.ranges.lin_vel_x = [fixed_lin_vel_x, fixed_lin_vel_x]
    env_cfg.commands.ranges.new_lin_vel_x = [fixed_lin_vel_x, fixed_lin_vel_x]
    env_cfg.commands.ranges.lin_vel_y = [fixed_lin_vel_y, fixed_lin_vel_y]
    env_cfg.commands.ranges.new_lin_vel_y = [fixed_lin_vel_y, fixed_lin_vel_y]
    env_cfg.commands.ranges.heading = [fixed_heading, fixed_heading]
    env_cfg.commands.ranges.new_heading = [fixed_heading, fixed_heading]
    if getattr(env_cfg, "terrain", None) is not None:
        max_valid_level = max(0, int(env_cfg.terrain.num_rows) - 1)
        env_cfg.terrain.max_init_terrain_level = min(
            env_cfg.terrain.max_init_terrain_level, max_valid_level
        )
    if getattr(env_cfg, "camera", None) is not None and env_cfg.camera.world_model:
        env_cfg.camera.update_wm = False
        env_cfg.camera.load_world_model_policy = True
        env_cfg.camera.load_world_model_policy_file = (
            args.load_world_model_path or args.resume_name
        )

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    train_cfg.runner.resume = True
    # The environment builder has already applied these three overrides. The
    # runner's train-config-only update path receives env_cfg=None, so do not ask
    # that shared helper to apply environment fields a second time.
    args.lin_vel_x = None
    args.lin_vel_y = None
    args.heading = None
    runner, _ = task_registry.make_alg_runner(
        env=env,
        name=args.task,
        args=args,
        train_cfg=train_cfg,
        log_root=None,
    )
    policy, _ = runner.get_inference_policy(device=env.device)

    # Start from a genuine robot reset and correct policy observation. The reset
    # performs one zero-action bootstrap step, so clear only the diagnostic map
    # afterward. The rolling memory is not a policy input in this experiment.
    obs_dict = env.reset()
    env.height_memory.zero_()
    env.height_memory_confidence.zero_()
    env.height_memory_valid.zero_()
    env.height_memory_residual_xy.zero_()
    env.height_memory_last_root_z.copy_(env.root_states[:, 2])

    settings = {
        "task": args.task,
        "algorithm": args.algo,
        "policy_run": str(Path(args.resume_name).resolve()),
        "policy_checkpoint": args.checkpoint_model,
        "world_model_run": str(Path(args.load_world_model_path or args.resume_name).resolve()),
        "num_envs": int(env.num_envs),
        "requested_duration_s": float(args.height_memory_diagnostic_duration),
        "fixed_command": {
            "lin_vel_x_mps": fixed_lin_vel_x,
            "lin_vel_y_mps": fixed_lin_vel_y,
            "heading_rad": fixed_heading,
            "heading_control_enabled": bool(env_cfg.commands.heading_command),
        },
        "supported_command_ranges_after_override": {
            "lin_vel_x_mps": list(env_cfg.commands.ranges.lin_vel_x),
            "new_lin_vel_x_mps": list(env_cfg.commands.ranges.new_lin_vel_x),
            "lin_vel_y_mps": list(env_cfg.commands.ranges.lin_vel_y),
            "new_lin_vel_y_mps": list(env_cfg.commands.ranges.new_lin_vel_y),
            "heading_rad": list(env_cfg.commands.ranges.heading),
            "new_heading_rad": list(env_cfg.commands.ranges.new_heading),
        },
        "headless": bool(args.headless),
        "sim_device": str(env.device),
    }
    diagnostic = ReferenceHeightMemoryDiagnostic(
        env=env,
        output_dir=output_dir,
        env_id=args.height_memory_diagnostic_env_id,
        seed=args.seed,
        settings=settings,
    )
    env.reference_height_memory_diagnostic = diagnostic

    requested_steps = args.height_memory_diagnostic_duration / float(env.dt)
    nearest_step = round(requested_steps)
    control_steps = (
        int(nearest_step)
        if math.isclose(requested_steps, nearest_step, rel_tol=1e-6, abs_tol=1e-9)
        else int(math.ceil(requested_steps))
    )
    print(
        f"[height_memory_diagnostic] running {control_steps} control steps, "
        f"fixed command=({fixed_lin_vel_x}, {fixed_lin_vel_y}, heading {fixed_heading}), "
        f"recording env {args.height_memory_diagnostic_env_id}"
    )
    with torch.inference_mode():
        for _ in range(control_steps):
            actions = policy(obs_dict)
            obs_dict, _, _, _ = env.step(actions.detach())
    diagnostic.close()
    summary = analyze_reference_height_memory_rollout(output_dir)
    print(f"Height-memory diagnostic complete: {output_dir}")
    return summary


if __name__ == "__main__":
    run(get_args())

