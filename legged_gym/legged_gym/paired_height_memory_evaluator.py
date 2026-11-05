"""Paired rolling-height-memory evaluation with a frozen velocity estimator."""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from legged_gym.velocity_estimator import load_velocity_estimator


EXPECTED_INPUT_LAYOUT = [
    ("projected_gravity", 0, 3),
    ("base_ang_vel_body", 3, 6),
    ("joint_pos", 6, 18),
    ("joint_vel", 18, 30),
    ("previous_action", 30, 42),
]


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


class PairedHeightMechanismTrace:
    """Capture both branches around warp/fusion for one selected environment."""

    def __init__(self, evaluator, env_id):
        self.evaluator = evaluator
        self.env = evaluator.env
        self.env_id = int(env_id)
        if not 0 <= self.env_id < self.env.num_envs:
            raise ValueError(
                f"Mechanism trace env ID {env_id} is outside [0, {self.env.num_envs})"
            )
        cfg = self.env.cfg.height_memory
        self.front_start = self.env._hm_x_index(cfg.front_x_min)
        self.branch = "reference"
        self.pending = {}
        self.records = defaultdict(list)

    def set_branch(self, branch):
        if branch not in ("reference", "estimator"):
            raise ValueError(branch)
        self.branch = branch

    def on_reset(self, env_ids):
        # Branch map clearing is owned by PairedHeightMemoryEvaluator.on_reset.
        # Episode metadata is likewise taken from the evaluator at finish_frame.
        return None

    def before_update(self):
        if self.branch in self.pending:
            raise RuntimeError(f"Unfinished mechanism trace for {self.branch}")
        index = self.env_id
        current = self.evaluator.current
        if current is None:
            raise RuntimeError("Mechanism trace update has no synchronized evaluator state")
        velocity = (
            current["simulator_velocity"]
            if self.branch == "reference"
            else current["map_velocity"]
        )
        self.pending[self.branch] = {
            "pre_confidence": self.env.height_memory_confidence[index].detach().clone(),
            "pre_height": self.env.height_memory[index].detach().clone(),
            "applied_velocity_xy": velocity[index].detach().clone(),
            "applied_translation_xy": (velocity[index] * self.env.dt).detach().clone(),
            "applied_yaw_update": (
                self.env.base_ang_vel[index, 2] * self.env.dt
            ).detach().clone(),
            "delta_root_z": (
                self.env.root_states[index, 2]
                - self.env.height_memory_last_root_z[index]
            ).detach().clone(),
        }

    def after_shift(self):
        item = self.pending.get(self.branch)
        if item is None:
            raise RuntimeError(f"Mechanism trace shift without pre-state for {self.branch}")
        index = self.env_id
        item["shifted_confidence"] = (
            self.env.height_memory_confidence[index].detach().clone()
        )
        item["shifted_height"] = self.env.height_memory[index].detach().clone()

    def after_fusion(self):
        item = self.pending.get(self.branch)
        if item is None or "shifted_confidence" not in item:
            raise RuntimeError(f"Mechanism trace fusion without shifted state for {self.branch}")
        index = self.env_id
        item["post_confidence"] = self.env.height_memory_confidence[index].detach().clone()
        item["post_height"] = self.env.height_memory[index].detach().clone()

    @staticmethod
    def _numpy(value):
        return value.detach().cpu().numpy()

    def finish_frame(self):
        if set(self.pending) != {"reference", "estimator"}:
            raise RuntimeError(
                f"Incomplete mechanism trace branches: {sorted(self.pending)}"
            )
        evaluator = self.evaluator
        current = evaluator.current
        index = self.env_id
        scalar = {
            "env_id": index,
            "episode_id": int(evaluator.episode_id[index]),
            "episode_step": int(evaluator.episode_step[index]),
            "simulation_step": int(current["simulation_step"]),
            "simulation_time_s": float(current["simulation_time"]),
            "reset": bool(current["reset"][index].item()),
            "truncated": bool(current["truncated"][index].item()),
            "terminated": bool(current["terminated"][index].item()),
            "camera_fused": bool(self.env.camera_front_updated_this_step),
        }
        for name, value in scalar.items():
            self.records[name].append(value)
        if scalar["camera_fused"]:
            front_height = self.env.camera_front_height_raw[index]
            front_valid = self.env.camera_front_height_valid[index]
        else:
            front_height = self.env.height_memory.new_zeros(
                (self.env.camera_front_height_raw.shape[1], self.env.hm_ny)
            )
            front_valid = self.env.height_memory_valid.new_zeros(front_height.shape)
        self.records["front_height"].append(self._numpy(front_height))
        self.records["front_valid"].append(self._numpy(front_valid))
        self.records["yaw_rate"].append(
            self._numpy(current["yaw_rate"][index])
        )
        self.records["estimator_input"].append(
            self._numpy(current["features"][index])
        )
        for branch, item in self.pending.items():
            for name, value in item.items():
                self.records[f"{branch}_{name}"].append(self._numpy(value))
        self.pending = {}
        self.branch = "reference"

    def save(self, path):
        if self.pending:
            raise RuntimeError("Mechanism trace closed with an incomplete frame")
        data = {name: np.asarray(values) for name, values in self.records.items()}
        np.savez_compressed(path, **data)
        return data


class PairedHeightMemoryEvaluator:
    """Own an independent comparison map while leaving the reference map active."""

    _STATE_NAMES = (
        "height_memory",
        "height_memory_confidence",
        "height_memory_last_root_z",
        "height_memory_valid",
        "height_memory_residual_xy",
    )
    _OUTPUT_NAMES = (
        "estimated_below_height",
        "estimated_below_confidence",
        "estimated_below_valid",
        "true_below_height",
        "estimated_below_scan",
        "true_below_scan",
        "below_scan_valid",
        "raw_below_scan_error",
        "below_scan_error",
    )

    def __init__(
        self,
        env,
        checkpoint_path,
        output_dir,
        velocity_source,
        seed,
        settings,
        identity_tolerance=1e-6,
        mechanism_trace_env_id=None,
    ):
        if velocity_source not in ("identity", "estimator"):
            raise ValueError("velocity_source must be 'identity' or 'estimator'")
        self.env = env
        self.velocity_source = velocity_source
        self.seed = int(seed)
        self.identity_tolerance = float(identity_tolerance)
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if any(self.output_dir.iterdir()):
            raise FileExistsError(f"Evaluation output is not empty: {self.output_dir}")

        self.checkpoint_path = str(Path(checkpoint_path).resolve())
        self.model, self.checkpoint = load_velocity_estimator(
            self.checkpoint_path, device=env.device
        )
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        checkpoint_layout = [
            (item["name"], int(item["slice"][0]), int(item["slice"][1]))
            for item in self.checkpoint.get("input_layout", [])
        ]
        if checkpoint_layout != EXPECTED_INPUT_LAYOUT:
            raise ValueError(f"Checkpoint input layout mismatch: {checkpoint_layout}")
        if self.model.input_dim != 42 or self.model.output_dim != 2:
            raise ValueError(f"Unexpected estimator dimensions: {self.model.model_config()}")

        # Attach only after the normal env.reset() bootstrap. Both branches begin
        # from the exact same already-initialized reference memory state.
        self.state = {
            name: getattr(env, name).detach().clone() for name in self._STATE_NAMES
        }
        self.hidden = None
        self.current = None
        self.episode_id = np.zeros(env.num_envs, dtype=np.int64)
        self.episode_step = np.zeros(env.num_envs, dtype=np.int64)
        self.pending_reset_ids = np.empty(0, dtype=np.int64)
        self.records = defaultdict(list)
        self.identity_max_height_abs = 0.0
        self.identity_max_confidence_abs = 0.0
        self.identity_mask_mismatches = 0
        self.identity_reset_frames = 0
        self.max_full_map_abs_difference = 0.0
        self.closed = False
        self.mechanism_trace = (
            PairedHeightMechanismTrace(self, mechanism_trace_env_id)
            if mechanism_trace_env_id is not None
            else None
        )
        if self.mechanism_trace is not None:
            if getattr(env, "reference_height_memory_diagnostic", None) is not None:
                raise RuntimeError("A reference height diagnostic is already attached")
            env.reference_height_memory_diagnostic = self.mechanism_trace

        cfg = env.cfg.height_memory
        below_end = env._hm_x_index(cfg.below_x_max) + 1
        front_start = env._hm_x_index(cfg.front_x_min)
        self.below_is_entirely_carried = below_end <= front_start
        self.configuration = {
            **settings,
            "seed": self.seed,
            "velocity_source": velocity_source,
            "checkpoint": self.checkpoint_path,
            "checkpoint_best_epoch": int(self.checkpoint.get("best_epoch", -1)),
            "checkpoint_best_validation_mse": float(
                self.checkpoint.get("best_validation_mse", float("nan"))
            ),
            "model_config": self.model.model_config(),
            "input_layout": self.checkpoint["input_layout"],
            "feature_timing": (
                "post-physics refreshed state after termination detection and before reset; "
                "previous_action is the clipped action for the completed interval"
            ),
            "map_timing": (
                "the cached full-body simulator/predicted xy velocity from that state is used "
                "by both map branches in the subsequent compute_observations update"
            ),
            "hidden_state_reset": (
                "terminal state is inferred first; only reset environment hidden states are "
                "zeroed before the first post-reset policy sample"
            ),
            "map_frame": "existing full-body-frame vx/vy plus existing body yaw-rate update",
            "identity_tolerance": self.identity_tolerance,
            "independent_map_storage": all(
                self.state[name].data_ptr() != getattr(env, name).data_ptr()
                for name in self._STATE_NAMES
            ),
            "below_crop_shape": [6, 11],
            "below_crop_is_entirely_carried_history": self.below_is_entirely_carried,
            "mechanism_trace_env_id": mechanism_trace_env_id,
            "height_memory_geometry": {
                "shape": [int(env.hm_nx), int(env.hm_ny)],
                "x_m": [float(cfg.x_min), float(cfg.x_max)],
                "y_m": [float(cfg.y_min), float(cfg.y_max)],
                "resolution_m": float(cfg.resolution),
                "front_start_row": int(front_start),
                "below_rows": [0, int(below_end)],
                "use_yaw": bool(cfg.use_yaw),
                "warp": "bilinear grid_sample, zero padding, align_corners=True",
            },
            "confidence_threshold_role": (
                "analysis/output classification only: continuous confidence is warped and fused; "
                "the thresholded below-valid mask does not feed recurrent map state or policy observations"
            ),
        }
        _write_json(self.output_dir / "configuration.json", self.configuration)

    def _features(self):
        features = torch.cat(
            (
                self.env.projected_gravity,
                self.env.base_ang_vel,
                self.env.dof_pos,
                self.env.dof_vel,
                self.env.actions,
            ),
            dim=1,
        )
        if features.shape != (self.env.num_envs, 42):
            raise RuntimeError(f"Live estimator feature shape is {tuple(features.shape)}")
        return features

    def on_post_physics_pre_reset(self):
        features = self._features()
        with torch.inference_mode():
            prediction, self.hidden = self.model.step(features, self.hidden)
        simulator_velocity = self.env.base_lin_vel[:, :2].detach().clone()
        self.current = {
            "features": features.detach().clone(),
            "prediction": prediction.detach().clone(),
            "simulator_velocity": simulator_velocity,
            "map_velocity": (
                simulator_velocity if self.velocity_source == "identity" else prediction.detach().clone()
            ),
            "reset": self.env.reset_buf.detach().clone(),
            "truncated": self.env.time_out_buf.detach().clone(),
            "terminated": (self.env.reset_buf & ~self.env.time_out_buf).detach().clone(),
            "command": self.env.control_interval_commands.detach().clone(),
            "yaw_rate": self.env.base_ang_vel[:, 2].detach().clone(),
            "simulation_step": int(self.env.common_step_counter),
            "simulation_time": float(self.env.common_step_counter * self.env.dt),
        }

    def on_reset(self, env_ids):
        if env_ids.numel() == 0:
            return
        if self.current is None:
            raise RuntimeError("Map reset occurred before synchronized estimator inference")
        self.pending_reset_ids = env_ids.detach().cpu().numpy().astype(np.int64)
        self.state["height_memory"][env_ids] = 0.0
        self.state["height_memory_confidence"][env_ids] = 0.0
        self.state["height_memory_last_root_z"][env_ids] = self.env.root_states[env_ids, 2]
        self.state["height_memory_valid"][env_ids] = False
        self.state["height_memory_residual_xy"][env_ids] = 0.0
        if self.hidden is not None:
            with torch.inference_mode():
                # Advanced indexing returns a temporary tensor, so calling
                # zero_() on ``self.hidden[:, env_ids, :]`` does not clear the
                # stored recurrent state.  Indexed assignment does.
                self.hidden[:, env_ids, :] = 0.0

    def _run_comparison_branch(self):
        reference_state = {name: getattr(self.env, name) for name in self._STATE_NAMES}
        reference_outputs = {
            name: getattr(self.env, name) for name in self._OUTPUT_NAMES if hasattr(self.env, name)
        }
        try:
            if self.mechanism_trace is not None:
                self.mechanism_trace.set_branch("estimator")
            for name in self._STATE_NAMES:
                setattr(self.env, name, self.state[name])
            self.env._update_height_memory(
                velocity_xy=self.current["map_velocity"], emit_debug=False
            )
            self.state = {name: getattr(self.env, name) for name in self._STATE_NAMES}
            comparison_outputs = {
                name: getattr(self.env, name).detach().clone()
                for name in self._OUTPUT_NAMES
                if hasattr(self.env, name)
            }
        finally:
            for name, value in reference_state.items():
                setattr(self.env, name, value)
            for name, value in reference_outputs.items():
                setattr(self.env, name, value)
            if self.mechanism_trace is not None:
                self.mechanism_trace.set_branch("reference")
        return comparison_outputs

    @staticmethod
    def _numpy(tensor):
        return tensor.detach().cpu().numpy()

    def after_reference_update(self):
        if self.current is None:
            raise RuntimeError("Reference map updated without synchronized velocity inference")
        reference_height = self.env.estimated_below_height.detach().clone()
        reference_confidence = self.env.estimated_below_confidence.detach().clone()
        reference_valid = self.env.estimated_below_valid.detach().clone()
        true_height = self.env.true_below_height.detach().clone()
        reference_full_height = self.env.height_memory.detach().clone()
        reference_full_confidence = self.env.height_memory_confidence.detach().clone()
        reference_full_valid = self.env.height_memory_valid.detach().clone()

        comparison = self._run_comparison_branch()
        if self.mechanism_trace is not None:
            self.mechanism_trace.finish_frame()
        estimator_height = comparison["estimated_below_height"]
        estimator_valid = comparison["estimated_below_valid"]
        estimator_confidence = comparison["estimated_below_confidence"]
        common = reference_valid & estimator_valid
        common_float = common.float()
        common_count = common.sum(dim=(1, 2))
        reference_error = reference_height - true_height
        estimator_error = estimator_height - true_height

        def frame_metric(error, power):
            numerator = ((error.abs() if power == 1 else error.square()) * common_float).sum(
                dim=(1, 2)
            )
            value = numerator / common_count.clamp_min(1)
            if power == 2:
                value = torch.sqrt(value)
            return torch.where(common_count > 0, value, torch.full_like(value, float("nan")))

        reference_mae = frame_metric(reference_error, 1)
        reference_rmse = frame_metric(reference_error, 2)
        estimator_mae = frame_metric(estimator_error, 1)
        estimator_rmse = frame_metric(estimator_error, 2)
        full_height_difference = (self.state["height_memory"] - reference_full_height).abs()
        self.max_full_map_abs_difference = max(
            self.max_full_map_abs_difference, float(full_height_difference.max().item())
        )

        identity_height = float(full_height_difference.max().item())
        identity_confidence = float(
            (self.state["height_memory_confidence"] - reference_full_confidence)
            .abs()
            .max()
            .item()
        )
        identity_mismatch = int(
            (self.state["height_memory_valid"] != reference_full_valid).sum().item()
        )
        self.identity_max_height_abs = max(self.identity_max_height_abs, identity_height)
        self.identity_max_confidence_abs = max(
            self.identity_max_confidence_abs, identity_confidence
        )
        self.identity_mask_mismatches += identity_mismatch
        if bool(self.current["reset"].any().item()):
            self.identity_reset_frames += 1

        num_envs = self.env.num_envs
        self.records["env_id"].append(np.arange(num_envs, dtype=np.int64))
        self.records["episode_id"].append(self.episode_id.copy())
        self.records["episode_step"].append(self.episode_step.copy())
        self.records["simulation_step"].append(
            np.full(num_envs, self.current["simulation_step"], dtype=np.int64)
        )
        self.records["simulation_time_s"].append(
            np.full(num_envs, self.current["simulation_time"], dtype=np.float64)
        )
        self.records["reset"].append(self._numpy(self.current["reset"]).astype(bool))
        self.records["truncated"].append(self._numpy(self.current["truncated"]).astype(bool))
        self.records["terminated"].append(self._numpy(self.current["terminated"]).astype(bool))
        self.records["camera_fused"].append(
            np.full(num_envs, bool(self.env.camera_front_updated_this_step), dtype=bool)
        )
        self.records["movement_command"].append(self._numpy(self.current["command"]).astype(np.float32))
        self.records["yaw_rate"].append(self._numpy(self.current["yaw_rate"]).astype(np.float32))
        self.records["simulator_velocity_xy"].append(
            self._numpy(self.current["simulator_velocity"]).astype(np.float32)
        )
        self.records["predicted_velocity_xy"].append(
            self._numpy(self.current["prediction"]).astype(np.float32)
        )
        self.records["reference_below_height"].append(self._numpy(reference_height).astype(np.float32))
        self.records["estimator_below_height"].append(self._numpy(estimator_height).astype(np.float32))
        self.records["true_below_height"].append(self._numpy(true_height).astype(np.float32))
        self.records["reference_below_confidence"].append(
            self._numpy(reference_confidence).astype(np.float32)
        )
        self.records["reference_below_valid"].append(self._numpy(reference_valid).astype(bool))
        self.records["estimator_below_valid"].append(self._numpy(estimator_valid).astype(bool))
        self.records["estimator_below_confidence"].append(
            self._numpy(estimator_confidence).astype(np.float32)
        )
        self.records["common_valid"].append(self._numpy(common).astype(bool))
        self.records["reference_valid_count"].append(
            self._numpy(reference_valid.sum(dim=(1, 2))).astype(np.int16)
        )
        self.records["estimator_valid_count"].append(
            self._numpy(estimator_valid.sum(dim=(1, 2))).astype(np.int16)
        )
        self.records["common_valid_count"].append(
            self._numpy(common_count).astype(np.int16)
        )
        for name, value in (
            ("reference_mae", reference_mae),
            ("reference_rmse", reference_rmse),
            ("estimator_mae", estimator_mae),
            ("estimator_rmse", estimator_rmse),
        ):
            self.records[name].append(self._numpy(value).astype(np.float32))
        self.records["full_map_height_max_abs_difference"].append(
            np.full(num_envs, identity_height, dtype=np.float32)
        )
        self.records["full_map_confidence_max_abs_difference"].append(
            np.full(num_envs, identity_confidence, dtype=np.float32)
        )
        self.records["full_map_mask_mismatch_count"].append(
            np.full(num_envs, identity_mismatch, dtype=np.int32)
        )

        reset_np = self._numpy(self.current["reset"]).astype(bool)
        self.episode_step += 1
        if reset_np.any():
            self.episode_id[reset_np] += 1
            self.episode_step[reset_np] = 0
        self.pending_reset_ids = np.empty(0, dtype=np.int64)
        self.current = None

    @staticmethod
    def _paired_metrics(reference, estimator, true, common):
        count = int(common.sum())
        if count == 0:
            return {
                "valid_cells": 0,
                "reference_mae_m": None,
                "reference_rmse_m": None,
                "estimator_mae_m": None,
                "estimator_rmse_m": None,
                "delta_mae_m": None,
                "delta_rmse_m": None,
            }
        reference_error = (reference - true)[common].astype(np.float64)
        estimator_error = (estimator - true)[common].astype(np.float64)
        reference_mae = float(np.mean(np.abs(reference_error)))
        estimator_mae = float(np.mean(np.abs(estimator_error)))
        reference_rmse = float(np.sqrt(np.mean(reference_error ** 2)))
        estimator_rmse = float(np.sqrt(np.mean(estimator_error ** 2)))
        return {
            "valid_cells": count,
            "reference_mae_m": reference_mae,
            "reference_rmse_m": reference_rmse,
            "estimator_mae_m": estimator_mae,
            "estimator_rmse_m": estimator_rmse,
            "delta_mae_m": estimator_mae - reference_mae,
            "delta_rmse_m": estimator_rmse - reference_rmse,
        }

    @staticmethod
    def _velocity_metrics(simulator, prediction):
        error = prediction - simulator
        return {
            "count": int(len(simulator)),
            "vx_mae_mps": float(np.mean(np.abs(error[:, 0]))),
            "vx_rmse_mps": float(np.sqrt(np.mean(error[:, 0] ** 2))),
            "vx_bias_mps": float(np.mean(error[:, 0])),
            "vy_mae_mps": float(np.mean(np.abs(error[:, 1]))),
            "vy_rmse_mps": float(np.sqrt(np.mean(error[:, 1] ** 2))),
            "vy_bias_mps": float(np.mean(error[:, 1])),
            "max_abs_mps": float(np.max(np.abs(error))),
        }

    def _summary(self, data):
        reference = data["reference_below_height"]
        estimator = data["estimator_below_height"]
        true = data["true_below_height"]
        common = data["common_valid"]
        overall = self._paired_metrics(reference, estimator, true, common)
        rows = len(data["env_id"])
        cell_total = rows * 66
        overall.update(
            {
                "reference_valid_coverage": float(data["reference_below_valid"].sum() / cell_total),
                "estimator_valid_coverage": float(data["estimator_below_valid"].sum() / cell_total),
                "common_valid_coverage": float(common.sum() / cell_total),
                "frames_without_common_valid_cells": int(
                    np.sum(data["common_valid_count"] == 0)
                ),
            }
        )

        episode_metrics = []
        for env_id, episode_id in sorted(
            set(zip(data["env_id"].tolist(), data["episode_id"].tolist()))
        ):
            mask = (data["env_id"] == env_id) & (data["episode_id"] == episode_id)
            metrics = self._paired_metrics(
                reference[mask], estimator[mask], true[mask], common[mask]
            )
            metrics.update(
                {
                    "env_id": int(env_id),
                    "episode_id": int(episode_id),
                    "frames": int(mask.sum()),
                    "completed": bool(data["reset"][mask].any()),
                    "termination": (
                        "timeout"
                        if data["truncated"][mask].any()
                        else "contact"
                        if data["terminated"][mask].any()
                        else "collection_end"
                    ),
                }
            )
            episode_metrics.append(metrics)

        paired_frame_delta = data["estimator_rmse"] - data["reference_rmse"]
        finite_delta = np.isfinite(paired_frame_delta)
        high_index = int(
            np.nanargmax(data["estimator_rmse"])
            if np.isfinite(data["estimator_rmse"]).any()
            else 0
        )
        if finite_delta.any():
            finite_indices = np.flatnonzero(finite_delta)
            median_delta = np.median(paired_frame_delta[finite_delta])
            typical_index = int(
                finite_indices[np.argmin(np.abs(paired_frame_delta[finite_delta] - median_delta))]
            )
            max_delta_index = int(np.nanargmax(paired_frame_delta))
        else:
            typical_index = high_index
            max_delta_index = high_index

        identity_pass = (
            self.identity_max_height_abs <= self.identity_tolerance
            and self.identity_max_confidence_abs <= self.identity_tolerance
            and self.identity_mask_mismatches == 0
        )
        termination_counts = Counter(item["termination"] for item in episode_metrics)
        return {
            "velocity_source": self.velocity_source,
            "rows": rows,
            "control_steps": int(len(np.unique(data["simulation_step"]))),
            "selected_environments": int(len(np.unique(data["env_id"]))),
            "simulation_time_per_environment_s": float(
                len(np.unique(data["simulation_step"])) * self.env.dt
            ),
            "combined_simulation_time_s": float(rows * self.env.dt),
            "episodes": len(episode_metrics),
            "completed_episodes": int(sum(item["completed"] for item in episode_metrics)),
            "termination_counts": dict(termination_counts),
            "reset_rows": int(data["reset"].sum()),
            "camera_fused_rows": int(data["camera_fused"].sum()),
            "map_metrics_on_common_valid_cells": overall,
            "carried_history_below_crop": {
                "all_below_valid_cells_are_carried": self.below_is_entirely_carried,
                "metrics": overall,
                "explanation": (
                    "The 6x11 below crop ends before the front-fusion rows begin; every valid "
                    "below cell was propagated from an earlier front observation."
                ),
            },
            "live_velocity_error": self._velocity_metrics(
                data["simulator_velocity_xy"], data["predicted_velocity_xy"]
            ),
            "identity_check": {
                "tolerance": self.identity_tolerance,
                "pass": identity_pass if self.velocity_source == "identity" else None,
                "max_height_abs": self.identity_max_height_abs,
                "max_confidence_abs": self.identity_max_confidence_abs,
                "mask_mismatch_cells_accumulated": self.identity_mask_mismatches,
                "reset_frames_checked": self.identity_reset_frames,
            },
            "largest_observed_differences": {
                "max_full_map_height_abs_m": self.max_full_map_abs_difference,
                "max_velocity_abs_mps": float(
                    np.max(
                        np.abs(
                            data["predicted_velocity_xy"] - data["simulator_velocity_xy"]
                        )
                    )
                ),
                "max_paired_frame_rmse_delta_m": (
                    float(paired_frame_delta[max_delta_index]) if finite_delta.any() else None
                ),
                "max_estimator_frame_rmse_m": (
                    float(data["estimator_rmse"][high_index])
                    if np.isfinite(data["estimator_rmse"][high_index])
                    else None
                ),
                "max_error_frame_row": high_index,
                "typical_frame_row": typical_index,
            },
            "episode_metrics": episode_metrics,
        }

    @staticmethod
    def _plot_snapshot(data, index, path, title):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        true = data["true_below_height"][index]
        reference = data["reference_below_height"][index]
        estimator = data["estimator_below_height"][index]
        ref_valid = data["reference_below_valid"][index]
        est_valid = data["estimator_below_valid"][index]
        limit = float(np.max(np.abs(np.stack((true, reference, estimator)))))
        limit = max(limit, 0.05)
        figure, axes = plt.subplots(2, 3, figsize=(11, 6.5), constrained_layout=True)
        for axis, values, name in zip(
            axes[0], (true, reference, estimator), ("terrain truth", "reference map", "estimator map")
        ):
            image = axis.imshow(values, vmin=-limit, vmax=limit, cmap="coolwarm", origin="lower")
            axis.set_title(name)
            figure.colorbar(image, ax=axis, shrink=0.75)
        axes[1, 0].imshow(ref_valid, vmin=0, vmax=1, cmap="gray", origin="lower")
        axes[1, 0].set_title("reference valid")
        axes[1, 1].imshow(np.where(ref_valid, reference - true, np.nan), cmap="coolwarm", origin="lower")
        axes[1, 1].set_title("reference error")
        axes[1, 2].imshow(np.where(est_valid, estimator - true, np.nan), cmap="coolwarm", origin="lower")
        axes[1, 2].set_title("estimator error")
        figure.suptitle(title)
        figure.savefig(path, dpi=150)
        plt.close(figure)

    def _plots(self, data, summary):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        groups = defaultdict(list)
        for index, key in enumerate(zip(data["env_id"], data["episode_id"])):
            groups[(int(key[0]), int(key[1]))].append(index)
        representative_key = max(groups, key=lambda key: len(groups[key]))
        indices = np.asarray(groups[representative_key], dtype=np.int64)
        time_axis = np.arange(len(indices)) * self.env.dt
        figure, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
        for component, name in enumerate(("vx", "vy")):
            axes[0].plot(time_axis, data["simulator_velocity_xy"][indices, component], label=f"sim {name}")
            axes[0].plot(time_axis, data["predicted_velocity_xy"][indices, component], "--", label=f"pred {name}")
        axes[0].set_ylabel("m/s")
        axes[0].legend(ncol=2)
        axes[1].plot(time_axis, data["reference_rmse"][indices], label="reference RMSE")
        axes[1].plot(time_axis, data["estimator_rmse"][indices], label="estimator RMSE")
        axes[1].set_ylabel("map error (m)")
        axes[1].legend()
        axes[2].plot(time_axis, data["reference_valid_count"][indices] / 66.0, label="reference")
        axes[2].plot(time_axis, data["estimator_valid_count"][indices] / 66.0, label="estimator")
        axes[2].plot(time_axis, data["common_valid_count"][indices] / 66.0, label="common")
        axes[2].set(xlabel="episode time (s)", ylabel="valid coverage")
        axes[2].legend()
        for axis in axes:
            axis.grid(True, alpha=0.25)
        figure.suptitle(
            f"env {representative_key[0]} episode {representative_key[1]} ({self.velocity_source})"
        )
        figure.savefig(self.output_dir / "representative_traces.png", dpi=150)
        plt.close(figure)

        largest = summary["largest_observed_differences"]
        typical_index = int(largest["typical_frame_row"])
        high_index = int(largest["max_error_frame_row"])
        self._plot_snapshot(
            data,
            typical_index,
            self.output_dir / "map_snapshot_typical.png",
            f"Typical frame row {typical_index}",
        )
        self._plot_snapshot(
            data,
            high_index,
            self.output_dir / "map_snapshot_high_error.png",
            f"High-error frame row {high_index}",
        )

    def close(self):
        if self.closed:
            return
        if self.current is not None:
            raise RuntimeError("Evaluation closed with an unrecorded control step")
        data = {name: np.concatenate(values, axis=0) for name, values in self.records.items()}
        np.savez_compressed(self.output_dir / "rollout.npz", **data)
        if self.mechanism_trace is not None:
            self.mechanism_trace.save(self.output_dir / "mechanism_trace.npz")
        summary = self._summary(data)
        _write_json(self.output_dir / "metrics.json", summary)
        self._plots(data, summary)
        self.closed = True
        print(json.dumps(summary, indent=2, sort_keys=True))
        print(f"Paired height-memory evaluation complete: {self.output_dir}")
        return summary
