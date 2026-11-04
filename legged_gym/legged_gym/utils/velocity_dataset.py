"""Synchronized, chunked logging for supervised base-velocity estimation."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import torch


SCHEMA_VERSION = 1


def _json_value(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


class VelocityDatasetLogger:
    """Collect policy-rate samples without retaining the full run in memory."""

    def __init__(self, env, cfg):
        self.env = env
        self.cfg = cfg
        self.output_dir = Path(os.path.abspath(os.path.expanduser(cfg.output_dir)))
        self.chunk_size = int(cfg.chunk_size)
        self.max_samples = int(cfg.max_samples)
        self.max_duration_s = float(cfg.duration_s)
        self.stop_probability = float(cfg.stop_probability)

        if self.chunk_size <= 0:
            raise ValueError("velocity_dataset.chunk_size must be positive")
        if self.max_samples <= 0 and self.max_duration_s <= 0.0:
            raise ValueError(
                "Dataset logging requires velocity_dataset.max_samples > 0 or "
                "velocity_dataset.duration_s > 0"
            )
        if not 0.0 <= self.stop_probability <= 1.0:
            raise ValueError("velocity_dataset.stop_probability must be in [0, 1]")
        if float(env.cfg.commands.resampling_time) < float(env.dt):
            raise ValueError(
                "Command resampling time must be at least one control timestep "
                f"({env.dt} s)"
            )

        configured_ids = list(cfg.env_ids)
        if configured_ids:
            env_ids = sorted(set(int(env_id) for env_id in configured_ids))
        else:
            env_ids = list(range(env.num_envs))
        invalid_ids = [env_id for env_id in env_ids if env_id < 0 or env_id >= env.num_envs]
        if invalid_ids:
            raise ValueError(
                f"velocity_dataset.env_ids contains invalid IDs {invalid_ids}; "
                f"valid range is [0, {env.num_envs - 1}]"
            )
        if not env_ids:
            raise ValueError("velocity_dataset.env_ids selected no environments")

        self.env_ids = np.asarray(env_ids, dtype=np.int64)
        self.env_ids_torch = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
        self._selected_index = {env_id: index for index, env_id in enumerate(env_ids)}
        self._episode_id = np.zeros(len(env_ids), dtype=np.int64)
        self._episode_step = np.zeros(len(env_ids), dtype=np.int64)

        if self.max_duration_s > 0.0:
            duration_steps = self.max_duration_s / float(env.dt)
            nearest_step = round(duration_steps)
            if math.isclose(duration_steps, nearest_step, rel_tol=1e-6, abs_tol=1e-9):
                self.max_control_steps = int(nearest_step)
            else:
                self.max_control_steps = int(math.ceil(duration_steps))
        else:
            self.max_control_steps = 0
        self.control_steps_recorded = 0
        self.sample_count = 0
        self.chunk_index = 0
        self.finished = False
        self._closed = False
        self.paused = False
        self._buffer_count = 0
        self._buffers: Dict[str, List[np.ndarray]] = {}

        self.output_dir.mkdir(parents=True, exist_ok=True)
        if any(self.output_dir.iterdir()):
            raise FileExistsError(
                f"Dataset directory is not empty: {self.output_dir}. "
                "Choose a new output directory to avoid mixing runs."
            )

        self.schema = self._build_schema(env.num_actions)
        self.metadata = self._build_metadata(env)
        self._write_metadata(complete=False)
        print(
            f"[velocity_dataset] logging envs {env_ids} to {self.output_dir} "
            f"(chunk_size={self.chunk_size})"
        )

    @staticmethod
    def _build_schema(num_actions: int) -> Dict[str, dict]:
        input_dim = 6 + 3 * num_actions
        return {
            "estimator_input": {
                "shape": [input_dim],
                "dtype": "float32",
                "units": "mixed; see input_layout",
                "role": "estimator_input",
            },
            "velocity_label": {
                "shape": [3],
                "dtype": "float32",
                "units": "m/s",
                "role": "training_label",
                "frame": "full body frame",
            },
            "movement_command": {
                "shape": [4],
                "dtype": "float32",
                "units": "[m/s, m/s, rad/s, rad]",
                "role": "diagnostic",
            },
            "projected_gravity": {
                "shape": [3], "dtype": "float32", "units": "unitless",
                "frame": "body", "role": "estimator_input_component",
            },
            "base_ang_vel_body": {
                "shape": [3], "dtype": "float32", "units": "rad/s",
                "frame": "body", "role": "estimator_input_component",
            },
            "joint_pos": {
                "shape": [num_actions], "dtype": "float32", "units": "rad",
                "role": "estimator_input_component",
            },
            "joint_vel": {
                "shape": [num_actions], "dtype": "float32", "units": "rad/s",
                "role": "estimator_input_component",
            },
            "previous_action": {
                "shape": [num_actions], "dtype": "float32", "units": "unitless",
                "role": "estimator_input_component",
            },
            "previous_action_raw": {
                "shape": [num_actions], "dtype": "float32", "units": "unitless",
                "role": "diagnostic",
            },
            "base_lin_vel_body": {
                "shape": [3], "dtype": "float32", "units": "m/s",
                "frame": "full body frame", "role": "label_source",
            },
            "base_lin_vel_yaw": {
                "shape": [3], "dtype": "float32", "units": "m/s",
                "frame": "yaw-aligned frame (world z retained)", "role": "diagnostic_label",
            },
            "base_lin_vel_world": {
                "shape": [3], "dtype": "float32", "units": "m/s",
                "frame": "simulator world", "role": "diagnostic_label",
            },
            "base_quat_world_xyzw": {
                "shape": [4], "dtype": "float32", "units": "unitless",
                "frame": "body orientation in simulator world", "role": "diagnostic",
            },
            "env_id": {"shape": [], "dtype": "int64", "units": "index"},
            "robot_asset_index": {"shape": [], "dtype": "int16", "units": "index"},
            "episode_id": {"shape": [], "dtype": "int64", "units": "index"},
            "episode_step": {"shape": [], "dtype": "int64", "units": "control steps"},
            "simulator_episode_step": {
                "shape": [], "dtype": "int64", "units": "control steps",
            },
            "simulation_step": {"shape": [], "dtype": "int64", "units": "control steps"},
            "simulation_time_s": {"shape": [], "dtype": "float64", "units": "s"},
            "control_dt_s": {"shape": [], "dtype": "float32", "units": "s"},
            "episode_start": {"shape": [], "dtype": "bool", "units": "boolean"},
            "episode_end": {"shape": [], "dtype": "bool", "units": "boolean"},
            "reset": {"shape": [], "dtype": "bool", "units": "boolean"},
            "terminated": {"shape": [], "dtype": "bool", "units": "boolean"},
            "truncated": {"shape": [], "dtype": "bool", "units": "boolean"},
            "action_latency_steps": {
                "shape": [], "dtype": "int16", "units": "physics substeps",
            },
        }

    def _build_metadata(self, env) -> dict:
        control_type = str(env.cfg.control.control_type)
        action_meaning = {
            "P": "clipped policy action; target rad = action_scale * action + default joint angle",
            "V": "clipped policy action; target rad/s = action_scale * action",
            "T": "clipped policy action; torque N*m = action_scale * action",
            "P_factors": "clipped policy action; delayed/scaled position target offset",
        }.get(control_type, f"clipped policy action interpreted by control_type={control_type}")
        input_layout = [
            {"name": "projected_gravity", "slice": [0, 3], "units": "unitless"},
            {"name": "base_ang_vel_body", "slice": [3, 6], "units": "rad/s"},
            {"name": "joint_pos", "slice": [6, 6 + env.num_actions], "units": "rad"},
            {
                "name": "joint_vel",
                "slice": [6 + env.num_actions, 6 + 2 * env.num_actions],
                "units": "rad/s",
            },
            {
                "name": "previous_action",
                "slice": [6 + 2 * env.num_actions, 6 + 3 * env.num_actions],
                "units": "unitless",
            },
        ]
        asset_names = list(getattr(env.cfg.asset, "asset_name", []))
        joint_order_by_asset = {}
        for index, asset in enumerate(getattr(env, "asset_list", [])):
            name = asset_names[index] if index < len(asset_names) else str(index)
            joint_order_by_asset[name] = list(env.gym.get_asset_dof_names(asset))

        return {
            "schema_version": SCHEMA_VERSION,
            "format": "chunked compressed NumPy NPZ",
            "complete": False,
            "sample_count": 0,
            "chunk_count": 0,
            "task": getattr(self.cfg, "task", None),
            "selected_env_ids": self.env_ids.tolist(),
            "num_vectorized_envs": int(env.num_envs),
            "control_dt_s": float(env.dt),
            "physics_dt_s": float(env.sim_params.dt),
            "control_decimation": int(env.cfg.control.decimation),
            "joint_order": list(env.dof_names),
            "joint_order_by_asset": joint_order_by_asset,
            "robot_asset_assignment": "robot_asset_index = env_id modulo number of configured assets",
            "joint_position_units": "rad; absolute URDF joint coordinates (not default-relative)",
            "joint_velocity_units": "rad/s",
            "orientation_representation": (
                "projected_gravity is the deployment-compatible estimator input: the world "
                "gravity unit vector [0,0,-1] rotated into the full body frame. The full "
                "xyzw world orientation quaternion is diagnostic only."
            ),
            "action_meaning": action_meaning,
            "action_scale": float(env.cfg.control.action_scale),
            "action_clip": float(env.cfg.normalization.clip_actions),
            "input_layout": input_layout,
            "label_layout": [
                {"name": "vx", "index": 0, "units": "m/s", "frame": "full body"},
                {"name": "vy", "index": 1, "units": "m/s", "frame": "full body"},
                {"name": "vz", "index": 2, "units": "m/s", "frame": "full body"},
            ],
            "movement_command_layout": [
                {"name": "command_vx", "index": 0, "units": "m/s"},
                {"name": "command_vy", "index": 1, "units": "m/s"},
                {"name": "command_yaw_rate", "index": 2, "units": "rad/s"},
                {"name": "heading_target", "index": 3, "units": "rad"},
            ],
            "label_leakage_guard": (
                "velocity_label/base_lin_vel_* are labels or diagnostics and are not included "
                "in estimator_input."
            ),
            "sample_timing": (
                "One sample is captured after the decimated physics interval and root/DOF "
                "state refresh, after termination detection, and before reset. State and "
                "velocity therefore describe the same post-physics instant. previous_action "
                "is self.actions: the clipped policy command issued for the just-completed "
                "control interval; self.last_actions would be one interval too old."
            ),
            "command_timing": (
                "movement_command is snapshotted at control-interval start, before physics. "
                "It is therefore the command seen by the policy action that governed this row, "
                "even when the post-physics callback resamples the next command before logging."
            ),
            "reset_semantics": (
                "episode_end/reset marks a pre-reset terminal sample. The following sample "
                "for that env has a new episode_id and episode_step=0. No reset-state values "
                "are written into the terminal row."
            ),
            "time_semantics": (
                "simulation_step/time are the absolute environment control clock and include "
                "the bootstrap step performed by env.reset(). episode_step is zero-based from "
                "the first collected policy sample; simulator_episode_step preserves the "
                "environment's raw episode_length_buf value."
            ),
            "frame_conventions": {
                "base_lin_vel_body": (
                    "simulator world linear velocity rotated by the inverse full base quaternion; "
                    "this is the current rolling-map translation source"
                ),
                "base_lin_vel_yaw": (
                    "simulator world velocity rotated by inverse yaw only; unlike the full body "
                    "frame it does not mix horizontal and vertical components under roll/pitch"
                ),
                "base_lin_vel_world": "raw simulator root-state linear velocity",
                "base_ang_vel_body": "simulator world angular velocity rotated by inverse full base quaternion",
            },
            "collection_limits": {
                "duration_s": self.max_duration_s,
                "max_control_steps": self.max_control_steps,
                "max_samples": self.max_samples,
                "chunk_size": self.chunk_size,
            },
            "command_collection": {
                "active_ranges": _json_value(env.command_ranges),
                "resampling_time_s": float(env.cfg.commands.resampling_time),
                "resampling_interval_control_steps": int(
                    env.cfg.commands.resampling_time / env.dt
                ),
                "heading_command": bool(env.cfg.commands.heading_command),
                "zero_command_threshold_enabled": bool(env.cfg.commands.zero_command),
                "dataset_stop_probability": self.stop_probability,
                "dataset_resampling_override_s": float(
                    self.cfg.command_resampling_time_s
                ),
                "heading_control": (
                    "command_yaw_rate = clip(0.5 * wrap_to_pi(heading_target - current_heading), "
                    "-1, 1) when heading_command is enabled"
                ),
            },
            "environment": {
                "asset_names": _json_value(asset_names),
                "control_type": control_type,
                "randomize_action_latency": bool(env.cfg.domain_rand.randomize_action_latency),
                "latency_range_s": _json_value(
                    getattr(env.cfg.domain_rand, "latency_range", None)
                ),
            },
            "schema": self.schema,
        }

    def _write_metadata(self, complete: bool) -> None:
        self.metadata["complete"] = bool(complete)
        self.metadata["sample_count"] = int(self.sample_count)
        self.metadata["chunk_count"] = int(self.chunk_index)
        temporary = self.output_dir / "metadata.json.tmp"
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(self.metadata, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, self.output_dir / "metadata.json")

    @staticmethod
    def _numpy(tensor: torch.Tensor) -> np.ndarray:
        return tensor.detach().cpu().numpy()

    def record(self) -> None:
        if self.finished or self._closed or self.paused:
            return
        if self.max_control_steps and self.control_steps_recorded >= self.max_control_steps:
            self.finish()
            return

        count = len(self.env_ids)
        if self.max_samples > 0:
            count = min(count, self.max_samples - self.sample_count)
        if count <= 0:
            self.finish()
            return

        ids_np = self.env_ids[:count]
        ids = self.env_ids_torch[:count]
        episode_ids = self._episode_id[:count].copy()
        episode_steps = self._episode_step[:count].copy()

        projected_gravity = self._numpy(self.env.projected_gravity[ids]).astype(np.float32)
        angular_velocity = self._numpy(self.env.base_ang_vel[ids]).astype(np.float32)
        joint_pos = self._numpy(self.env.dof_pos[ids]).astype(np.float32)
        joint_vel = self._numpy(self.env.dof_vel[ids]).astype(np.float32)
        previous_action = self._numpy(self.env.actions[ids]).astype(np.float32)
        previous_action_raw = self._numpy(self.env.policy_actions_raw[ids]).astype(np.float32)
        body_velocity = self._numpy(self.env.base_lin_vel[ids]).astype(np.float32)
        movement_command = self._numpy(
            self.env.control_interval_commands[ids]
        ).astype(np.float32)
        world_velocity = self._numpy(self.env.root_states[ids, 7:10]).astype(np.float32)
        quaternion = self._numpy(self.env.base_quat[ids]).astype(np.float32)

        yaw = self._numpy(self.env.yaw[ids]).astype(np.float32)
        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)
        yaw_velocity = np.empty_like(world_velocity)
        yaw_velocity[:, 0] = cos_yaw * world_velocity[:, 0] + sin_yaw * world_velocity[:, 1]
        yaw_velocity[:, 1] = -sin_yaw * world_velocity[:, 0] + cos_yaw * world_velocity[:, 1]
        yaw_velocity[:, 2] = world_velocity[:, 2]

        reset = self._numpy(self.env.reset_buf[ids]).astype(bool)
        truncated = self._numpy(self.env.time_out_buf[ids]).astype(bool)
        terminated = reset & ~truncated
        estimator_input = np.concatenate(
            (projected_gravity, angular_velocity, joint_pos, joint_vel, previous_action),
            axis=1,
        ).astype(np.float32)

        arrays = {
            "estimator_input": estimator_input,
            "velocity_label": body_velocity.copy(),
            "movement_command": movement_command,
            "projected_gravity": projected_gravity,
            "base_ang_vel_body": angular_velocity,
            "joint_pos": joint_pos,
            "joint_vel": joint_vel,
            "previous_action": previous_action,
            "previous_action_raw": previous_action_raw,
            "base_lin_vel_body": body_velocity,
            "base_lin_vel_yaw": yaw_velocity,
            "base_lin_vel_world": world_velocity,
            "base_quat_world_xyzw": quaternion,
            "env_id": ids_np.copy(),
            "robot_asset_index": (
                ids_np % max(1, len(getattr(self.env, "asset_list", [])))
            ).astype(np.int16),
            "episode_id": episode_ids,
            "episode_step": episode_steps,
            "simulator_episode_step": self._numpy(
                self.env.episode_length_buf[ids]
            ).astype(np.int64),
            "simulation_step": np.full(count, self.env.common_step_counter, dtype=np.int64),
            "simulation_time_s": np.full(
                count, self.env.common_step_counter * self.env.dt, dtype=np.float64
            ),
            "control_dt_s": np.full(count, self.env.dt, dtype=np.float32),
            "episode_start": episode_steps == 0,
            "episode_end": reset.copy(),
            "reset": reset,
            "terminated": terminated,
            "truncated": truncated,
            "action_latency_steps": np.full(
                count, self.env.action_latency_steps, dtype=np.int16
            ),
        }
        self._episode_step[:count] += 1
        self.sample_count += count
        self.control_steps_recorded += 1
        self._append(arrays)

        reached_sample_limit = self.max_samples > 0 and self.sample_count >= self.max_samples
        reached_duration = (
            self.max_control_steps > 0
            and self.control_steps_recorded >= self.max_control_steps
        )
        if reached_sample_limit or reached_duration:
            self.finish()

    def on_reset(self, env_ids: Iterable[int]) -> None:
        """Advance per-env episode IDs after the simulator has closed an episode."""
        if self._closed:
            return
        if isinstance(env_ids, torch.Tensor):
            reset_ids = env_ids.detach().cpu().tolist()
        else:
            reset_ids = list(env_ids)
        for env_id in reset_ids:
            selected = self._selected_index.get(int(env_id))
            if selected is None or self._episode_step[selected] == 0:
                continue
            self._episode_id[selected] += 1
            self._episode_step[selected] = 0

    def _append(self, arrays: Dict[str, np.ndarray]) -> None:
        for name, array in arrays.items():
            self._buffers.setdefault(name, []).append(array)
        self._buffer_count += len(next(iter(arrays.values())))
        if self._buffer_count >= self.chunk_size:
            self._flush()

    def _flush(self) -> None:
        if self._buffer_count == 0:
            return
        arrays = {name: np.concatenate(parts, axis=0) for name, parts in self._buffers.items()}
        chunk_path = self.output_dir / f"chunk_{self.chunk_index:06d}.npz"
        temporary = self.output_dir / f".{chunk_path.name}.tmp.npz"
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, chunk_path)
        self.chunk_index += 1
        self._buffers.clear()
        self._buffer_count = 0
        self._write_metadata(complete=False)

    def finish(self) -> None:
        if self.finished:
            return
        self._flush()
        self.finished = True
        self._write_metadata(complete=True)
        print(
            f"[velocity_dataset] complete: {self.sample_count} samples in "
            f"{self.chunk_index} chunks at {self.output_dir}"
        )

    def abort(self) -> None:
        """Flush a partial run while retaining complete=false in metadata."""
        if self._closed:
            return
        self._flush()
        self._write_metadata(complete=False)
        self._closed = True

    def close(self) -> None:
        if self._closed:
            return
        if not self.finished:
            self.finish()
        self._closed = True
