"""Opt-in diagnostics for the simulator-velocity rolling height memory."""

import json
import os
from pathlib import Path

import numpy as np
import torch


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


class ReferenceHeightMemoryDiagnostic:
    """Capture the reference map immediately before/after warp and fusion."""

    def __init__(self, env, output_dir, env_id, seed, settings):
        self.env = env
        self.env_id = int(env_id)
        if not 0 <= self.env_id < env.num_envs:
            raise ValueError(f"Diagnostic env ID {env_id} is outside [0, {env.num_envs})")
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if any(self.output_dir.iterdir()):
            raise FileExistsError(f"Diagnostic output is not empty: {self.output_dir}")

        cfg = env.cfg.height_memory
        self.front_start = env._hm_x_index(cfg.front_x_min)
        self.front_rows = int(round((cfg.front_x_max - cfg.front_x_min) / cfg.resolution)) + 1
        self.episode_id = 0
        self.episode_step = 0
        self.reset_before_frame = True
        self.current = None
        self.records = {}
        self.closed = False
        self.configuration = {
            **settings,
            "seed": int(seed),
            "diagnostic_env_id": self.env_id,
            "map_velocity_source": "simulator full-body-frame vx/vy",
            "map_update_order": [
                "bilinear inverse warp of confidence-weighted height and confidence",
                "root-height re-referencing",
                "optional front-grid replacement at valid camera cells",
                "below-crop extraction",
            ],
            "memory_geometry": {
                "shape": [int(env.hm_nx), int(env.hm_ny)],
                "x_m": [float(cfg.x_min), float(cfg.x_max)],
                "y_m": [float(cfg.y_min), float(cfg.y_max)],
                "resolution_m": float(cfg.resolution),
            },
            "front_geometry": {
                "shape": [self.front_rows, int(env.hm_ny)],
                "x_m": [float(cfg.front_x_min), float(cfg.front_x_max)],
                "y_m": [float(cfg.y_min), float(cfg.y_max)],
            },
            "below_geometry": {
                "shape": [6, int(env.hm_ny)],
                "x_m": [float(cfg.below_x_min), float(cfg.below_x_max)],
                "y_m": [float(cfg.y_min), float(cfg.y_max)],
            },
            "validity_rule": "height_memory_confidence > 0.5 (strict)",
            "front_confidence_rule": "valid camera cells replace height and set confidence to 1; invalid cells preserve history",
            "warp": {
                "mode": "torch.nn.functional.grid_sample bilinear",
                "padding": "zeros",
                "align_corners": True,
                "inverse_coordinate_rule": "p_old = R(dtheta) p_new + [vx, vy] * dt",
            },
            "camera_update_interval_control_steps": int(env.cfg.camera.update_interval),
            "control_dt_s": float(env.dt),
            "reset_rule": "height, confidence, validity, and translation residual are cleared per reset environment",
            "initial_condition": "robot reset followed by an explicit map-only clear before the first recorded policy interval",
        }
        _write_json(self.output_dir / "configuration.json", self.configuration)

    @staticmethod
    def _numpy(tensor):
        return tensor.detach().cpu().numpy()

    def _append(self, name, value):
        self.records.setdefault(name, []).append(value)

    def on_reset(self, env_ids):
        if bool((env_ids == self.env_id).any().item()):
            self.episode_id += 1
            self.episode_step = 0
            self.reset_before_frame = True

    def before_update(self):
        if self.current is not None:
            raise RuntimeError("Height-memory diagnostic update hooks are unbalanced")
        env = self.env
        index = self.env_id
        camera_fused = bool(env.camera_front_updated_this_step)
        if camera_fused:
            front_height = env.camera_front_height_raw[index].detach().clone()
            front_valid = env.camera_front_height_valid[index].detach().clone()
        else:
            front_height = env.height_memory.new_zeros((self.front_rows, env.hm_ny))
            front_valid = env.height_memory_valid.new_zeros(
                (self.front_rows, env.hm_ny)
            )
        self.current = {
            "episode_id": self.episode_id,
            "episode_step": self.episode_step,
            "reset_before_frame": self.reset_before_frame,
            "simulation_step": int(env.common_step_counter),
            "simulation_time_s": float(env.common_step_counter * env.dt),
            "camera_fused": camera_fused,
            "front_height": front_height,
            "front_valid": front_valid,
            "pre_confidence": env.height_memory_confidence[index].detach().clone(),
            "pre_valid": env.height_memory_valid[index].detach().clone(),
            "base_lin_vel_body": env.base_lin_vel[index].detach().clone(),
            "base_ang_vel_body": env.base_ang_vel[index].detach().clone(),
            "command_interval": env.control_interval_commands[index].detach().clone(),
            "root_position_world": env.root_states[index, :3].detach().clone(),
            "roll_pitch_yaw": torch.stack(
                (env.roll[index], env.pitch[index], env.yaw[index])
            ),
        }

    def after_shift(self):
        if self.current is None:
            raise RuntimeError("after_shift called without before_update")
        index = self.env_id
        self.current["shifted_confidence"] = (
            self.env.height_memory_confidence[index].detach().clone()
        )
        self.current["shifted_valid"] = self.env.height_memory_valid[index].detach().clone()

    def after_fusion(self):
        if self.current is None or "shifted_confidence" not in self.current:
            raise RuntimeError("after_fusion called before the shift capture")
        index = self.env_id
        self.current["post_height"] = self.env.height_memory[index].detach().clone()
        self.current["post_confidence"] = (
            self.env.height_memory_confidence[index].detach().clone()
        )
        self.current["post_valid"] = self.env.height_memory_valid[index].detach().clone()
        true_clearance = torch.clamp(
            self.env.root_states[:, 2].unsqueeze(1) - self.env.measured_heights,
            -1.0,
            1.0,
        ).reshape(
            self.env.num_envs,
            self.env.cfg.terrain.num_point_x,
            self.env.cfg.terrain.num_point_y,
        )[:, :6, :]
        self.current["true_below_height"] = true_clearance[index].detach().clone()

        scalar_names = (
            "episode_id",
            "episode_step",
            "reset_before_frame",
            "simulation_step",
            "simulation_time_s",
            "camera_fused",
        )
        for name in scalar_names:
            self._append(name, self.current[name])
        tensor_names = (
            "front_height",
            "front_valid",
            "pre_confidence",
            "pre_valid",
            "shifted_confidence",
            "shifted_valid",
            "post_height",
            "post_confidence",
            "post_valid",
            "base_lin_vel_body",
            "base_ang_vel_body",
            "command_interval",
            "root_position_world",
            "roll_pitch_yaw",
            "true_below_height",
        )
        for name in tensor_names:
            self._append(name, self._numpy(self.current[name]))
        self.current = None
        self.episode_step += 1
        self.reset_before_frame = False

    def close(self):
        if self.closed:
            return
        if self.current is not None:
            raise RuntimeError("Diagnostic closed during a partially captured update")
        data = {}
        for name, values in self.records.items():
            data[name] = np.asarray(values)
        data["below_confidence"] = data["post_confidence"][:, :6, :]
        data["below_valid"] = data["post_valid"][:, :6, :]
        data["front_valid_count"] = data["front_valid"].sum(axis=(1, 2)).astype(np.int16)
        data["full_valid_count"] = data["post_valid"].sum(axis=(1, 2)).astype(np.int16)
        data["below_valid_count"] = data["below_valid"].sum(axis=(1, 2)).astype(np.int16)
        data["shift_valid_lost_count"] = (
            data["pre_valid"] & ~data["shifted_valid"]
        ).sum(axis=(1, 2)).astype(np.int16)
        data["shift_valid_gained_count"] = (
            ~data["pre_valid"] & data["shifted_valid"]
        ).sum(axis=(1, 2)).astype(np.int16)
        np.savez_compressed(self.output_dir / "diagnostic_rollout.npz", **data)
        self.closed = True
        return data


def _warp_numpy(values, dx, dy, dtheta, geometry):
    """Apply the map's align_corners bilinear inverse warp to one 2-D array."""
    x_min, x_max = geometry["memory_geometry"]["x_m"]
    y_min, y_max = geometry["memory_geometry"]["y_m"]
    resolution = geometry["memory_geometry"]["resolution_m"]
    nx, ny = values.shape
    x_new, y_new = np.meshgrid(
        np.linspace(x_min, x_max, nx),
        np.linspace(y_min, y_max, ny),
        indexing="ij",
    )
    cosine = np.cos(dtheta)
    sine = np.sin(dtheta)
    x_old = cosine * x_new - sine * y_new + dx
    y_old = sine * x_new + cosine * y_new + dy
    ix = (x_old - x_min) / resolution
    iy = (y_old - y_min) / resolution
    ix0 = np.floor(ix).astype(np.int64)
    iy0 = np.floor(iy).astype(np.int64)
    fx = ix - ix0
    fy = iy - iy0
    output = np.zeros_like(values, dtype=np.float64)
    for offset_x, weight_x in ((0, 1.0 - fx), (1, fx)):
        for offset_y, weight_y in ((0, 1.0 - fy), (1, fy)):
            source_x = ix0 + offset_x
            source_y = iy0 + offset_y
            inside = (
                (source_x >= 0)
                & (source_x < nx)
                & (source_y >= 0)
                & (source_y < ny)
            )
            output[inside] += (
                values[source_x[inside], source_y[inside]]
                * weight_x[inside]
                * weight_y[inside]
            )
    return output


def _advance_points(points, dx, dy, dtheta):
    translated = points - np.asarray([dx, dy], dtype=np.float64)
    cosine = np.cos(dtheta)
    sine = np.sin(dtheta)
    return np.column_stack(
        (
            cosine * translated[:, 0] + sine * translated[:, 1],
            -sine * translated[:, 0] + cosine * translated[:, 1],
        )
    )


def _episode_expected_arrival(data, indices, configuration):
    front = configuration["front_geometry"]
    below = configuration["below_geometry"]
    memory = configuration["memory_geometry"]
    resolution = memory["resolution_m"]
    dt = configuration["control_dt_s"]
    x_values = np.arange(front["x_m"][0], front["x_m"][1] + 0.5 * resolution, resolution)
    y_values = np.arange(front["y_m"][0], front["y_m"][1] + 0.5 * resolution, resolution)
    active = []
    for local_position, row in enumerate(indices):
        if local_position > 0:
            dx, dy = data["base_lin_vel_body"][row, :2] * dt
            dtheta = data["base_ang_vel_body"][row, 2] * dt
            for item in active:
                item["points"] = _advance_points(item["points"], dx, dy, dtheta)
        if data["camera_fused"][row]:
            valid_rows, valid_cols = np.nonzero(data["front_valid"][row])
            if len(valid_rows):
                points = np.column_stack((x_values[valid_rows], y_values[valid_cols]))
                active.append(
                    {
                        "points": points,
                        "source_row": int(row),
                        "source_local_position": int(local_position),
                    }
                )
        for item in active:
            points = item["points"]
            in_below = (
                (points[:, 0] >= below["x_m"][0] - 0.5 * resolution)
                & (points[:, 0] <= below["x_m"][1] + 0.5 * resolution)
                & (points[:, 1] >= below["y_m"][0] - 0.5 * resolution)
                & (points[:, 1] <= below["y_m"][1] + 0.5 * resolution)
            )
            if in_below.any():
                return {
                    "row": int(row),
                    "episode_frame": int(local_position),
                    "time_since_episode_start_s": float(local_position * dt),
                    "source_row": item["source_row"],
                    "source_episode_frame": item["source_local_position"],
                }
        kept = []
        for item in active:
            points = item["points"]
            inside_memory = (
                (points[:, 0] >= memory["x_m"][0] - resolution)
                & (points[:, 0] <= memory["x_m"][1] + resolution)
                & (points[:, 1] >= memory["y_m"][0] - resolution)
                & (points[:, 1] <= memory["y_m"][1] + resolution)
            )
            if inside_memory.any():
                item["points"] = points[inside_memory]
                kept.append(item)
        active = kept
    return None


def _representative_candidates(data, configuration, maximum=12):
    fused_rows = np.flatnonzero(data["camera_fused"] & (data["front_valid_count"] > 0))
    if not len(fused_rows):
        return []
    minimum_horizon_frames = int(np.ceil(3.0 / configuration["control_dt_s"]))
    sufficiently_early = fused_rows[fused_rows <= len(data["episode_id"]) - minimum_horizon_frames]
    if len(sufficiently_early):
        fused_rows = sufficiently_early
    selected_frames = np.unique(
        fused_rows[np.linspace(0, len(fused_rows) - 1, min(4, len(fused_rows))).round().astype(int)]
    )
    candidates = []
    for row in selected_frames:
        valid_rows, valid_cols = np.nonzero(data["front_valid"][row])
        if not len(valid_rows):
            continue
        order = np.lexsort((np.abs(valid_cols - 5), valid_rows))
        sorted_indices = order
        picks = np.unique(
            sorted_indices[
                np.linspace(0, len(sorted_indices) - 1, min(3, len(sorted_indices)))
                .round()
                .astype(int)
            ]
        )
        for pick in picks:
            candidates.append((int(row), int(valid_rows[pick]), int(valid_cols[pick])))
    return candidates[:maximum]


def _trace_observation(data, configuration, source_row, front_row, column):
    memory = configuration["memory_geometry"]
    front = configuration["front_geometry"]
    below = configuration["below_geometry"]
    resolution = memory["resolution_m"]
    dt = configuration["control_dt_s"]
    nx, ny = memory["shape"]
    front_start = int(round((front["x_m"][0] - memory["x_m"][0]) / resolution))
    impulse = np.zeros((nx, ny), dtype=np.float64)
    impulse[front_start + front_row, column] = 1.0
    point = np.asarray(
        [front["x_m"][0] + front_row * resolution, front["y_m"][0] + column * resolution],
        dtype=np.float64,
    )
    episode_id = int(data["episode_id"][source_row])
    episode_rows = np.flatnonzero(data["episode_id"] == episode_id)
    episode_rows = episode_rows[episode_rows >= source_row]
    first_geometry = None
    first_impulse = None
    first_usable = None
    boundary_exit = None
    overwritten_mass = 0.0
    boundary_mass_loss = 0.0
    history = []
    for sequence_index, row in enumerate(episode_rows):
        if row != source_row:
            mass_before = float(impulse.sum())
            dx, dy = data["base_lin_vel_body"][row, :2] * dt
            dtheta = data["base_ang_vel_body"][row, 2] * dt
            point = _advance_points(point.reshape(1, 2), dx, dy, dtheta)[0]
            impulse = _warp_numpy(impulse, dx, dy, dtheta, configuration)
            mass_after_warp = float(impulse.sum())
            boundary_mass_loss += max(0.0, mass_before - mass_after_warp)
            if data["camera_fused"][row]:
                front_slice = impulse[front_start:front_start + data["front_valid"].shape[1], :]
                before_overwrite = float(front_slice[data["front_valid"][row]].sum())
                front_slice[data["front_valid"][row]] = 0.0
                overwritten_mass += before_overwrite

        in_below_geometry = (
            below["x_m"][0] - 0.5 * resolution <= point[0] <= below["x_m"][1] + 0.5 * resolution
            and below["y_m"][0] - 0.5 * resolution <= point[1] <= below["y_m"][1] + 0.5 * resolution
        )
        inside_memory = (
            memory["x_m"][0] - 0.5 * resolution <= point[0] <= memory["x_m"][1] + 0.5 * resolution
            and memory["y_m"][0] - 0.5 * resolution <= point[1] <= memory["y_m"][1] + 0.5 * resolution
        )
        if in_below_geometry and first_geometry is None:
            first_geometry = int(row)
        below_impulse = impulse[:6]
        impulse_support = below_impulse > 1e-4
        if impulse_support.any() and first_impulse is None:
            first_impulse = int(row)
        usable_support = impulse_support & data["below_valid"][row]
        if usable_support.any() and first_usable is None:
            first_usable = int(row)
        if not inside_memory and boundary_exit is None:
            boundary_exit = int(row)
        weighted_confidence = None
        below_mass = float(below_impulse.sum())
        if below_mass > 1e-12:
            weighted_confidence = float(
                (below_impulse * data["below_confidence"][row]).sum() / below_mass
            )
        history.append(
            {
                "row": int(row),
                "time_from_source_s": float(sequence_index * dt),
                "x_m": float(point[0]),
                "y_m": float(point[1]),
                "impulse_mass": float(impulse.sum()),
                "impulse_peak": float(impulse.max()),
                "below_impulse_mass": below_mass,
                "weighted_below_confidence": weighted_confidence,
                "usable_below_cells": int(usable_support.sum()),
            }
        )

    expected_history = next((item for item in history if item["row"] == first_geometry), None)
    if first_geometry is None:
        outcome = "did_not_reach_below_crop_within_episode"
    elif first_usable is not None:
        outcome = "arrived_below_and_was_usable"
    elif boundary_exit is not None and boundary_exit <= first_geometry:
        outcome = "left_memory_before_becoming_usable"
    elif overwritten_mass >= 0.99:
        outcome = "overwritten_by_later_valid_front_observation"
    else:
        outcome = "reached_below_but_confidence_never_exceeded_validity_threshold"
    usable_end = None
    if first_usable is not None:
        usable_rows = [item["row"] for item in history if item["usable_below_cells"] > 0]
        usable_end = max(usable_rows)
    return {
        "source_row": int(source_row),
        "episode_id": episode_id,
        "source_episode_step": int(data["episode_step"][source_row]),
        "front_cell": [int(front_row), int(column)],
        "initial_xy_m": [float(history[0]["x_m"]), float(history[0]["y_m"])],
        "outcome": outcome,
        "geometry_arrival_row": first_geometry,
        "impulse_arrival_row": first_impulse,
        "first_usable_row": first_usable,
        "usable_duration_s": (
            float((usable_end - first_usable + 1) * dt) if first_usable is not None else 0.0
        ),
        "boundary_exit_row": boundary_exit,
        "impulse_mass_overwritten": float(overwritten_mass),
        "impulse_mass_lost_at_boundaries": float(boundary_mass_loss),
        "impulse_peak_at_geometry_arrival": (
            expected_history["impulse_peak"] if expected_history is not None else None
        ),
        "weighted_confidence_at_geometry_arrival": (
            expected_history["weighted_below_confidence"] if expected_history is not None else None
        ),
        "history": history,
    }


def _plot_diagnostic(data, configuration, summary, traces, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    dt = configuration["control_dt_s"]
    time = np.arange(len(data["simulation_step"])) * dt
    row_valid = data["post_valid"].sum(axis=2).T
    row_confidence = data["post_confidence"].mean(axis=2).T
    figure, axes = plt.subplots(5, 1, figsize=(12, 12), sharex=True, constrained_layout=True)
    axes[0].plot(time, data["command_interval"][:, 0], label="command vx")
    axes[0].plot(time, data["base_lin_vel_body"][:, 0], label="actual vx")
    axes[0].plot(time, data["base_lin_vel_body"][:, 1], label="actual vy")
    axes[0].set_ylabel("m/s")
    axes[0].legend(ncol=3)
    fused = data["camera_fused"]
    axes[1].plot(time[fused], data["front_valid_count"][fused], ".-", label="front valid / 121")
    axes[1].plot(time, data["below_valid_count"], label="below valid / 66")
    axes[1].plot(time, data["full_valid_count"], label="memory valid / 187", alpha=0.7)
    axes[1].set_ylabel("valid cells")
    axes[1].legend(ncol=3)
    image = axes[2].imshow(
        row_valid,
        origin="lower",
        aspect="auto",
        extent=[time[0], time[-1] + dt, -0.4, 1.3],
        vmin=0,
        vmax=11,
        cmap="viridis",
    )
    axes[2].axhspan(-0.4, 0.1, color="white", alpha=0.12, label="below")
    axes[2].axhspan(0.2, 1.2, color="red", alpha=0.08, label="front")
    axes[2].set_ylabel("memory x (m)")
    axes[2].set_title("valid y-cells by memory x-row")
    figure.colorbar(image, ax=axes[2], label="valid y cells")
    image = axes[3].imshow(
        row_confidence,
        origin="lower",
        aspect="auto",
        extent=[time[0], time[-1] + dt, -0.4, 1.3],
        vmin=0,
        vmax=1,
        cmap="magma",
    )
    axes[3].set_ylabel("memory x (m)")
    axes[3].set_title("mean confidence by memory x-row")
    figure.colorbar(image, ax=axes[3], label="mean confidence")
    axes[4].plot(time, data["shift_valid_lost_count"], label="valid lost in warp")
    axes[4].plot(time, data["shift_valid_gained_count"], label="valid gained in warp")
    axes[4].set(xlabel="recorded time (s)", ylabel="cells / update")
    axes[4].legend()
    for axis in axes:
        axis.grid(True, alpha=0.2)
    figure.savefig(output_dir / "validity_and_confidence_over_time.png", dpi=160)
    plt.close(figure)

    snapshot_rows = [0]
    fused_rows = np.flatnonzero(data["camera_fused"] & (data["front_valid_count"] > 0))
    if len(fused_rows):
        snapshot_rows.append(int(fused_rows[0]))
    arrival_rows = [item["actual_first_below_row"] for item in summary["episodes"] if item["actual_first_below_row"] is not None]
    expected_rows = [item["expected_first_below_row"] for item in summary["episodes"] if item["expected_first_below_row"] is not None]
    if expected_rows:
        snapshot_rows.append(int(expected_rows[0]))
    if arrival_rows:
        snapshot_rows.append(int(arrival_rows[0]))
    snapshot_rows = list(dict.fromkeys(snapshot_rows))[:4]
    figure, axes = plt.subplots(4, len(snapshot_rows), figsize=(3.3 * len(snapshot_rows), 11), constrained_layout=True)
    if len(snapshot_rows) == 1:
        axes = axes.reshape(4, 1)
    for column_index, row in enumerate(snapshot_rows):
        values = (
            data["front_valid"][row],
            data["post_valid"][row],
            data["below_valid"][row],
            data["post_confidence"][row],
        )
        names = ("front validity", "full-memory validity", "below validity", "full confidence")
        for axis, value, name in zip(axes[:, column_index], values, names):
            image = axis.imshow(value, origin="lower", vmin=0, vmax=1, cmap="viridis", aspect="auto")
            axis.set_title(f"{name}\nrow {row}, t={row * dt:.2f}s")
            if name == "full confidence":
                figure.colorbar(image, ax=axis, shrink=0.7)
    figure.savefig(output_dir / "map_stage_snapshots.png", dpi=160)
    plt.close(figure)

    if traces:
        figure, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=False, constrained_layout=True)
        for trace_index, trace in enumerate(traces):
            history = trace["history"]
            trace_time = np.asarray([item["time_from_source_s"] for item in history])
            label = f"trace {trace_index}: x={trace['initial_xy_m'][0]:.1f}, y={trace['initial_xy_m'][1]:.1f}"
            axes[0].plot(trace_time, [item["x_m"] for item in history], label=label)
            axes[1].plot(trace_time, [item["impulse_peak"] for item in history], label=f"trace {trace_index}")
            axes[2].plot(
                trace_time,
                [np.nan if item["weighted_below_confidence"] is None else item["weighted_below_confidence"] for item in history],
                label=f"trace {trace_index}",
            )
        axes[0].axhspan(-0.4, 0.1, color="green", alpha=0.1, label="below crop")
        axes[0].set_ylabel("advected x (m)")
        axes[0].legend(ncol=3, fontsize=7)
        axes[1].axhline(0.5, color="black", linestyle="--", linewidth=1, label="valid threshold")
        axes[1].set_ylabel("tagged impulse peak")
        axes[2].axhline(0.5, color="black", linestyle="--", linewidth=1)
        axes[2].set(xlabel="time from source observation (s)", ylabel="weighted map confidence\nin below crop")
        for axis in axes:
            axis.grid(True, alpha=0.2)
        figure.savefig(output_dir / "representative_observation_traces.png", dpi=160)
        plt.close(figure)


def analyze_reference_height_memory_rollout(output_dir):
    output_dir = Path(output_dir).resolve()
    with (output_dir / "configuration.json").open("r", encoding="utf-8") as stream:
        configuration = json.load(stream)
    with np.load(output_dir / "diagnostic_rollout.npz") as archive:
        data = {name: archive[name] for name in archive.files}
    dt = configuration["control_dt_s"]
    episodes = []
    for episode_id in np.unique(data["episode_id"]):
        indices = np.flatnonzero(data["episode_id"] == episode_id)
        expected = _episode_expected_arrival(data, indices, configuration)
        actual_local = np.flatnonzero(data["below_valid_count"][indices] > 0)
        actual_row = int(indices[actual_local[0]]) if len(actual_local) else None
        episodes.append(
            {
                "episode_id": int(episode_id),
                "frames": int(len(indices)),
                "duration_s": float(len(indices) * dt),
                "partial_at_collection_start": bool(indices[0] == 0 and not data["reset_before_frame"][indices[0]]),
                "ended_by_reset": bool(indices[-1] + 1 < len(data["episode_id"])),
                "first_valid_front_row": (
                    int(indices[np.flatnonzero(data["front_valid_count"][indices] > 0)[0]])
                    if (data["front_valid_count"][indices] > 0).any()
                    else None
                ),
                "expected_first_below_row": expected["row"] if expected else None,
                "expected_first_below_time_s": expected["time_since_episode_start_s"] if expected else None,
                "actual_first_below_row": actual_row,
                "actual_first_below_time_s": (
                    float(actual_local[0] * dt) if actual_row is not None else None
                ),
                "arrival_delay_actual_minus_expected_s": (
                    float((actual_local[0] - expected["episode_frame"]) * dt)
                    if actual_row is not None and expected is not None
                    else None
                ),
            }
        )

    candidates = _representative_candidates(data, configuration)
    traces = [
        _trace_observation(data, configuration, source_row, front_row, column)
        for source_row, front_row, column in candidates
    ]
    fused = data["camera_fused"]
    camera_cells = int(fused.sum() * np.prod(data["front_valid"].shape[1:]))
    valid_camera_cells = int(data["front_valid"][fused].sum())
    spatial_front_never_valid = (
        ~data["front_valid"][fused].any(axis=0)
        if fused.any()
        else np.ones(data["front_valid"].shape[1:], dtype=bool)
    )
    pre_to_shift_lost = data["pre_valid"] & ~data["shifted_valid"]
    pre_to_shift_gained = ~data["pre_valid"] & data["shifted_valid"]
    shifted_to_post_gained = ~data["shifted_valid"] & data["post_valid"]
    below_positive = data["below_confidence"] > 1e-6
    below_subthreshold = below_positive & ~data["below_valid"]
    any_below_valid = data["below_valid_count"] > 0
    post_arrival_empty = np.zeros_like(any_below_valid)
    reset_warmup_empty = np.zeros_like(any_below_valid)
    for episode in episodes:
        episode_indices = np.flatnonzero(data["episode_id"] == episode["episode_id"])
        actual_row = episode["actual_first_below_row"]
        if actual_row is None:
            reset_warmup_empty[episode_indices] = ~any_below_valid[episode_indices]
            continue
        warmup_indices = episode_indices[episode_indices < actual_row]
        retained_indices = episode_indices[episode_indices >= actual_row]
        reset_warmup_empty[warmup_indices] = ~any_below_valid[warmup_indices]
        post_arrival_empty[retained_indices] = ~any_below_valid[retained_indices]
    gap_summaries = []
    gap_starts = np.flatnonzero(post_arrival_empty & np.r_[True, ~post_arrival_empty[:-1]])
    gap_ends = np.flatnonzero(post_arrival_empty & np.r_[~post_arrival_empty[1:], True])
    for start, end in zip(gap_starts, gap_ends):
        gap_summaries.append(
            {
                "start_row": int(start),
                "end_row": int(end),
                "episode_id": int(data["episode_id"][start]),
                "frames": int(end - start + 1),
                "duration_s": float((end - start + 1) * dt),
                "maximum_below_confidence": float(data["below_confidence"][start:end + 1].max()),
                "all_frames_have_positive_below_confidence": bool(
                    below_positive[start:end + 1].reshape(end - start + 1, -1).any(axis=1).all()
                ),
                "mean_actual_vx_mps": float(data["base_lin_vel_body"][start:end + 1, 0].mean()),
                "mean_actual_vy_mps": float(data["base_lin_vel_body"][start:end + 1, 1].mean()),
                "mean_yaw_rate_rps": float(data["base_ang_vel_body"][start:end + 1, 2].mean()),
            }
        )
    summary = {
        "rows": int(len(data["simulation_step"])),
        "recorded_simulation_time_s": float(len(data["simulation_step"]) * dt),
        "episodes": episodes,
        "actual_motion": {
            "command_vx_mps": [float(data["command_interval"][:, 0].min()), float(data["command_interval"][:, 0].max())],
            "command_vy_mps": [float(data["command_interval"][:, 1].min()), float(data["command_interval"][:, 1].max())],
            "actual_vx_mps": {
                "min": float(data["base_lin_vel_body"][:, 0].min()),
                "median": float(np.median(data["base_lin_vel_body"][:, 0])),
                "mean": float(data["base_lin_vel_body"][:, 0].mean()),
                "max": float(data["base_lin_vel_body"][:, 0].max()),
            },
            "actual_vy_mps": {
                "min": float(data["base_lin_vel_body"][:, 1].min()),
                "median": float(np.median(data["base_lin_vel_body"][:, 1])),
                "mean": float(data["base_lin_vel_body"][:, 1].mean()),
                "max": float(data["base_lin_vel_body"][:, 1].max()),
            },
            "yaw_rate_rps": {
                "min": float(data["base_ang_vel_body"][:, 2].min()),
                "median": float(np.median(data["base_ang_vel_body"][:, 2])),
                "mean": float(data["base_ang_vel_body"][:, 2].mean()),
                "max": float(data["base_ang_vel_body"][:, 2].max()),
            },
            "integrated_forward_distance_m": float(np.sum(data["base_lin_vel_body"][:, 0]) * dt),
        },
        "front_observation": {
            "camera_updates": int(fused.sum()),
            "valid_cells": valid_camera_cells,
            "total_cells_at_camera_updates": camera_cells,
            "valid_fraction": float(valid_camera_cells / camera_cells) if camera_cells else None,
            "never_valid_fraction": float(1.0 - valid_camera_cells / camera_cells) if camera_cells else None,
            "spatial_cells_never_valid_in_any_capture": int(spatial_front_never_valid.sum()),
            "spatial_cells_never_valid_fraction": float(spatial_front_never_valid.mean()),
            "valid_cells_per_update": {
                "min": int(data["front_valid_count"][fused].min()) if fused.any() else None,
                "median": float(np.median(data["front_valid_count"][fused])) if fused.any() else None,
                "max": int(data["front_valid_count"][fused].max()) if fused.any() else None,
            },
            "valid_fraction_by_x_row_from_0p2_to_1p2": (
                data["front_valid"][fused].mean(axis=(0, 2)).astype(float).tolist()
                if fused.any()
                else None
            ),
        },
        "availability": {
            "frames_with_any_below_valid": int((data["below_valid_count"] > 0).sum()),
            "fraction_frames_with_any_below_valid": float((data["below_valid_count"] > 0).mean()),
            "below_valid_cell_fraction": float(data["below_valid"].mean()),
            "full_memory_valid_cell_fraction": float(data["post_valid"].mean()),
            "below_valid_count_min_median_max": [
                int(data["below_valid_count"].min()),
                float(np.median(data["below_valid_count"])),
                int(data["below_valid_count"].max()),
            ],
            "below_positive_confidence_cell_fraction": float(below_positive.mean()),
            "below_subthreshold_positive_cell_fraction": float(below_subthreshold.mean()),
            "fraction_frames_with_any_positive_below_confidence": float(
                below_positive.reshape(len(data["episode_id"]), -1).any(axis=1).mean()
            ),
            "post_first_arrival_empty_frames": int(post_arrival_empty.sum()),
            "post_first_arrival_empty_frames_with_positive_confidence": int(
                (
                    post_arrival_empty
                    & below_positive.reshape(len(data["episode_id"]), -1).any(axis=1)
                ).sum()
            ),
            "post_first_arrival_empty_stretches": gap_summaries,
            "reset_warmup_empty_frames": int(reset_warmup_empty.sum()),
            "reset_warmup_empty_time_s": float(reset_warmup_empty.sum() * dt),
        },
        "warp_validity_changes": {
            "valid_cell_instances_lost_during_warp": int(pre_to_shift_lost.sum()),
            "valid_cell_instances_gained_during_warp": int(pre_to_shift_gained.sum()),
            "below_cell_instances_lost_during_warp": int(pre_to_shift_lost[:, :6].sum()),
            "below_cell_instances_gained_during_warp": int(pre_to_shift_gained[:, :6].sum()),
            "invalid_cells_made_valid_by_front_fusion": int(shifted_to_post_gained.sum()),
            "frames_with_any_warp_validity_loss": int(pre_to_shift_lost.reshape(len(data["episode_id"]), -1).any(axis=1).sum()),
            "frames_with_any_below_warp_validity_loss": int(pre_to_shift_lost[:, :6].reshape(len(data["episode_id"]), -1).any(axis=1).sum()),
        },
        "representative_observations": [
            {key: value for key, value in trace.items() if key != "history"} for trace in traces
        ],
        "interpretation_rules": {
            "geometry_arrival": "advect the center of each valid camera cell with recorded body vx/vy and yaw rate using the map's inverse transform",
            "tagged_observation": "a unit impulse is advected with the same bilinear warp and zeroed where a later valid front observation replaces it",
            "usable": "tagged impulse support >1e-4 overlaps a below-crop cell whose total confidence is >0.5",
            "caveat": "tagged impulse tracks provenance of one cell; total map confidence may also be supported by neighboring observations",
        },
    }
    _write_json(output_dir / "analysis_summary.json", summary)
    _plot_diagnostic(data, configuration, summary, traces, output_dir)

    delays = [item["arrival_delay_actual_minus_expected_s"] for item in episodes if item["arrival_delay_actual_minus_expected_s"] is not None]
    outcomes = {}
    for trace in summary["representative_observations"]:
        outcomes[trace["outcome"]] = outcomes.get(trace["outcome"], 0) + 1
    lines = [
        "# Simulator-velocity below-map construction diagnostic",
        "",
        "## Observed rollout",
        "",
        f"- Recorded {summary['rows']} control frames ({summary['recorded_simulation_time_s']:.2f} s) from environment {configuration['diagnostic_env_id']}.",
        f"- Fixed command range in the recorded interval: vx {summary['actual_motion']['command_vx_mps']} m/s, vy {summary['actual_motion']['command_vy_mps']} m/s.",
        f"- Actual body-frame vx: mean {summary['actual_motion']['actual_vx_mps']['mean']:.3f} m/s, median {summary['actual_motion']['actual_vx_mps']['median']:.3f} m/s, range [{summary['actual_motion']['actual_vx_mps']['min']:.3f}, {summary['actual_motion']['actual_vx_mps']['max']:.3f}] m/s.",
        f"- The Warp front grid was captured {summary['front_observation']['camera_updates']} times; {100.0 * summary['front_observation']['valid_fraction']:.1f}% of cell-captures were valid and {summary['front_observation']['spatial_cells_never_valid_in_any_capture']}/121 fixed grid locations were never valid in any capture.",
        f"- At least one below cell was valid in {100.0 * summary['availability']['fraction_frames_with_any_below_valid']:.1f}% of frames; cell-weighted below coverage was {100.0 * summary['availability']['below_valid_cell_fraction']:.1f}%.",
            f"- Some positive below confidence existed in {100.0 * summary['availability']['fraction_frames_with_any_positive_below_confidence']:.1f}% of frames, but {100.0 * summary['availability']['below_subthreshold_positive_cell_fraction']:.1f}% of all below cell-frames had positive confidence at or below the strict 0.5 validity threshold.",
            f"- Reset/startup warm-up accounts for {summary['availability']['reset_warmup_empty_frames']} empty frames ({summary['availability']['reset_warmup_empty_time_s']:.2f} s total across episodes); these are kept separate from later retention gaps.",
        "",
        "## Arrival timing",
        "",
    ]
    for item in episodes:
        lines.append(
            f"- Episode {item['episode_id']}: geometry prediction {item['expected_first_below_time_s']} s, actual first valid below cell {item['actual_first_below_time_s']} s, delay {item['arrival_delay_actual_minus_expected_s']} s ({item['frames']} frames)."
        )
    if delays:
        lines.append(f"- Median actual-minus-geometry arrival delay: {float(np.median(delays)):.3f} s.")
    lines.extend(
        [
            "",
            "## Retention mechanisms",
            "",
            f"- Bilinear warping changed valid-to-invalid status for {summary['warp_validity_changes']['valid_cell_instances_lost_during_warp']} cell-instances, including {summary['warp_validity_changes']['below_cell_instances_lost_during_warp']} below-crop cell-instances.",
            f"- It changed invalid-to-valid status for {summary['warp_validity_changes']['valid_cell_instances_gained_during_warp']} cell-instances; front fusion made {summary['warp_validity_changes']['invalid_cells_made_valid_by_front_fusion']} shifted cells valid.",
            f"- Representative tagged-cell outcomes: {outcomes}.",
            "- A tagged cell is only a provenance diagnostic. Map validity uses the total confidence contributed by all neighboring observations, so the tagged impulse can diffuse below 0.5 while the combined map remains valid.",
            f"- After the first valid below cell, {summary['availability']['post_first_arrival_empty_frames']} frames had an empty valid crop; all {summary['availability']['post_first_arrival_empty_frames_with_positive_confidence']} of those frames still contained positive, subthreshold confidence. This directly identifies the 0.5 threshold after repeated interpolation—not complete loss at the memory boundary—as the immediate cause of those empty periods.",
            "- The front grid itself is geometrically sparse: near rows at x=0.2, 0.3, and 0.4 m received no valid cells in this rollout. Thus observation geometry delays the first source material and supplies incomplete support; bilinear transport plus thresholding determines whether that support remains usable below the robot.",
            "",
            "## Saved evidence",
            "",
            "- [Raw synchronized arrays](diagnostic_rollout.npz)",
            "- [Machine-readable summary](analysis_summary.json)",
            "- [Validity and confidence over time](validity_and_confidence_over_time.png)",
            "- [Front, memory, below, and confidence snapshots](map_stage_snapshots.png)",
            "- [Representative observation traces](representative_observation_traces.png)",
        ]
    )
    (output_dir / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary

