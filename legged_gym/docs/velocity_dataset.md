# Synchronized velocity-estimation dataset

Dataset collection is disabled by default. Enabling it does not change the policy observation, reward, reset, rolling height memory, or its velocity source.

## Sample definition

A row is captured once per policy/control interval at the following point in `LeggedRobot.post_physics_step()`:

1. all decimated physics substeps have completed;
2. root, rigid-body, contact, and DOF tensors have been refreshed;
3. body-frame velocity, angular velocity, orientation, and projected gravity have been recomputed;
4. termination and timeout flags have been computed;
5. the row is written;
6. only then are terminated environments reset.

Thus every terminal row contains the terminal state and its matching label. It never contains a reset state with a terminal velocity. `episode_id`, `episode_step`, `episode_start`, and `episode_end` make sequence boundaries explicit independently for every vectorized environment.

At state time `t`, `previous_action` is the clipped policy action issued for the just-completed interval `(t-1, t]`. In the implementation this is `self.actions`, not `self.last_actions`; `last_actions` is already one interval older at the logging point. `previous_action_raw` preserves the policy output before action clipping. `action_latency_steps` records how many physics substeps used `last_actions` when action-latency randomization was active.

The bootstrap zero-action step performed internally by `env.reset()` is deliberately not collected. The first row is produced by the first policy action after reset. `simulation_step` and `simulation_time_s` remain the absolute environment clock (and therefore include that bootstrap interval), while `episode_step` is zero-based from the first collected policy row and `simulator_episode_step` preserves the raw environment episode counter.

`movement_command = [vx, vy, yaw_rate, heading_target]` is diagnostic only and is not included in `estimator_input`. It is copied at the beginning of the control interval, before physics and before the post-physics resampling callback. On a resampling boundary, the row therefore retains the command that governed the recorded action and transition, not the newly sampled command for the next interval.

## Estimator input and label

For the repository's 12-DOF quadrupeds, `estimator_input` has 42 raw, unscaled, noise-free values:

| Slice | Signal | Units |
|---|---|---|
| `0:3` | projected gravity in the body frame | unitless |
| `3:6` | base angular velocity in the body frame | rad/s |
| `6:18` | absolute joint position | rad |
| `18:30` | joint velocity | rad/s |
| `30:42` | preceding clipped policy action | unitless |

The runtime Isaac Gym DOF order is saved as `joint_order` and `joint_order_by_asset` in `metadata.json`; every row also has `robot_asset_index`. With the checked-in default `DOG_NAME=go2`, the URDF order is `FL_hip_joint`, `FL_thigh_joint`, `FL_calf_joint`, `FR_hip_joint`, `FR_thigh_joint`, `FR_calf_joint`, `RL_hip_joint`, `RL_thigh_joint`, `RL_calf_joint`, `RR_hip_joint`, `RR_thigh_joint`, `RR_calf_joint`. Always use the per-asset metadata order when collecting with `DOG_NAMES` or another robot.

`velocity_label` has `[vx, vy, vz]` in m/s in the full body frame. Initial training can select columns `0:2`. No linear-velocity field is present in `estimator_input`; the label and diagnostic velocities must not be concatenated into the GRU input.

For position control, the saved clipped action means `joint_target = default_joint_angle + action_scale * action`. The actual control type, action scale, clip, joint ordering, and units are stored in `metadata.json`.

## Coordinate frames

- `base_lin_vel_world` is the simulator root-state velocity in world axes.
- `base_lin_vel_body` and `velocity_label` rotate world velocity by the inverse full base quaternion. This is also the current translation source used by `_shift_height_memory_using_velocity()`.
- `base_lin_vel_yaw` rotates world velocity by inverse yaw only and retains world vertical velocity.
- `base_quat_world_xyzw` supplies the full orientation needed to reproduce either conversion.
- `projected_gravity` is the world gravity unit vector rotated into the body frame and is the deployment-compatible orientation input.

The rolling grid is horizontal/yaw-local, but its existing update currently uses the x/y components of the full-body velocity. Those differ from yaw-aligned horizontal velocity under roll or pitch. Collection records both definitions and does not alter the map.

## Movement commands

The stage-1 collection launcher does not replace commands with fixed values. By default it preserves the task's command generator:

- easy and hard terrain ranges both sample `vx` and `vy` uniformly from `[-1, 1] m/s`;
- the desired heading is sampled from `[-3.14, 3.14] rad`;
- commands resample every `10 s` and whenever an environment resets;
- heading control computes `yaw_rate = clip(0.5 * wrap_to_pi(target_heading - current_heading), -1, 1) rad/s` every control step, so the configured direct yaw-rate range is not sampled;
- `zero_command=True` zeroes translational commands whose sampled planar norm is at most `0.2 m/s`, providing occasional stationary translation commands.

These are the ranges in the active stage-1 configuration and in the configuration saved beside `model_10000.pt`. They cover forward/backward, lateral, varying planar speeds, heading-controlled turns, and occasional stopping commands. This establishes the checkpoint's intended command support; actual tracking quality still requires a simulator rollout.

Two optional, dataset-only controls retain those supported ranges:

- `--velocity_dataset_command_resampling_time SECONDS` shortens or lengthens the existing resampling interval;
- `--velocity_dataset_stop_probability P` converts a fraction `P` of newly sampled commands into full stops by setting x/y/yaw-rate to zero and the heading target to the robot's current heading.

Both default to disabled (`0`), so ordinary training/play and default collection behavior are unchanged.
In heading mode, a sampled stop holds the heading measured at the resampling instant. The heading controller may subsequently issue a small corrective yaw-rate command as the robot drifts, while translational x/y commands remain zero. `movement_command` records those interval-by-interval corrections.

## Storage

Each output directory contains `metadata.json` and numbered compressed `chunk_*.npz` files. Memory is bounded by the configured chunk size plus at most one vectorized control-step batch. A nonempty output directory is rejected so runs cannot be mixed accidentally. Metadata describes every array, the collection limits, frames, timing, and controller configuration.

## Collect with the checked-in stage-1 policy

From `/home/madhout/repos/MGDP/legged_gym`, this uses the repository's existing `model_10000.pt` and stage-1 run directory:

```bash
python scripts/collect_velocity_dataset.py \
  --task random_dog_stage1 \
  --algo MGDP \
  --resume_name "$PWD/models/MGDP/stage1/001" \
  --checkpoint_model model_10000.pt \
  --load_world_model_path "$PWD/models/MGDP/stage1/001" \
  --num_envs 2 \
  --sim_device cuda:0 \
  --render_device 0 \
  --graphics_device_num 0 \
  --headless \
  --velocity_dataset \
  --velocity_dataset_dir "$PWD/datasets/velocity_stage1_short" \
  --velocity_dataset_env_ids 0,1 \
  --velocity_dataset_duration 2.0 \
  --velocity_dataset_chunk_size 256
```

Use a new `--velocity_dataset_dir` for each run. `--velocity_dataset_max_samples` may replace or accompany `--velocity_dataset_duration`; when both are supplied, collection stops at the first limit. `--velocity_dataset_env_ids` is optional and defaults to all environments.

`--velocity_dataset_duration` is policy/control simulation time, not wall-clock time. It is converted to `duration / control_dt` recorded intervals when that ratio is integral within floating-point tolerance, otherwise it rounds up to the next interval. `--velocity_dataset_max_samples` counts total rows across all selected environments, not rows per environment; for two selected environments, one complete control interval normally contributes two rows.

For a short transition/reset test, the episode length is `20 s`, so a `22 s` run guarantees a timeout reset if no earlier terrain/contact reset occurs. This example reuses resampling with a shorter supported interval and makes stops frequent enough to inspect:

```bash
python scripts/collect_velocity_dataset.py \
  --task random_dog_stage1 \
  --algo MGDP \
  --resume_name "$PWD/models/MGDP/stage1/001" \
  --checkpoint_model model_10000.pt \
  --load_world_model_path "$PWD/models/MGDP/stage1/001" \
  --num_envs 2 \
  --sim_device cuda:0 \
  --render_device 0 \
  --graphics_device_num 0 \
  --headless \
  --velocity_dataset \
  --velocity_dataset_dir "$PWD/datasets/velocity_stage1_transitions" \
  --velocity_dataset_env_ids 0,1 \
  --velocity_dataset_duration 22.0 \
  --velocity_dataset_command_resampling_time 2.0 \
  --velocity_dataset_stop_probability 0.2 \
  --velocity_dataset_chunk_size 1024
```

## Inspect

```bash
cd /home/madhout/repos/MGDP/legged_gym
python scripts/inspect_velocity_dataset.py datasets/velocity_stage1_short
```

The inspector streams chunks, reports per-environment sample and episode counts, shapes and units, checks all floating arrays for NaN/Inf, and validates timestamps and episode/reset boundaries. It also reports actual body-frame velocity ranges/quantiles, achieved versus commanded directional coverage, rightward tracking, episode lengths and termination reasons, robot assets, and whether terrain identifiers were recorded. It writes `velocity_episode.png` for one representative actual/command trace and `velocity_distribution.png` for actual planar-velocity distributions. Use `--env-id` and `--episode-id` to select another trace or `--no-plot` for checks only.
