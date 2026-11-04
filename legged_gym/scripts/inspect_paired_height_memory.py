#!/usr/bin/env python3
"""Inspect movement coverage and temporal boundaries in a paired-map rollout."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path)
    return parser.parse_args()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def inspect(experiment_dir):
    experiment_dir = experiment_dir.resolve()
    configuration = json.loads((experiment_dir / "configuration.json").read_text())
    base_metrics = json.loads((experiment_dir / "metrics.json").read_text())
    with np.load(experiment_dir / "rollout.npz", allow_pickle=False) as stored:
        data = {name: stored[name] for name in stored.files}

    count = len(data["env_id"])
    command = data["movement_command"]
    velocity = data["simulator_velocity_xy"]
    threshold = 0.1
    command_masks = {
        "forward": command[:, 0] > threshold,
        "backward": command[:, 0] < -threshold,
        "left": command[:, 1] > threshold,
        "right": command[:, 1] < -threshold,
        "turning": np.abs(command[:, 2]) > threshold,
        "translation_stop": np.linalg.norm(command[:, :2], axis=1) <= 1e-4,
        "full_stop": (np.linalg.norm(command[:, :2], axis=1) <= 1e-4)
        & (np.abs(command[:, 2]) <= threshold),
    }
    speed = np.linalg.norm(velocity, axis=1)
    actual_masks = {
        "forward": velocity[:, 0] > threshold,
        "backward": velocity[:, 0] < -threshold,
        "left": velocity[:, 1] > threshold,
        "right": velocity[:, 1] < -threshold,
        "near_stationary": speed <= threshold,
        "turning": np.abs(data["yaw_rate"]) > threshold,
    }

    command_transitions = 0
    continuity_errors = []
    last_by_env = {}
    target_by_env = {}
    group_indices = defaultdict(list)
    group_transition_count = defaultdict(int)
    for row in range(count):
        env_id = int(data["env_id"][row])
        episode_id = int(data["episode_id"][row])
        episode_step = int(data["episode_step"][row])
        simulation_step = int(data["simulation_step"][row])
        reset = bool(data["reset"][row])
        key = (env_id, episode_id)
        group_indices[key].append(row)
        target = command[row, [0, 1, 3]]
        previous_target = target_by_env.get(env_id)
        if previous_target is not None and not np.allclose(
            target, previous_target, rtol=0.0, atol=1e-6
        ):
            command_transitions += 1
            group_transition_count[key] += 1
        target_by_env[env_id] = target.copy()

        previous = last_by_env.get(env_id)
        if previous is not None:
            if simulation_step != previous[2] + 1:
                continuity_errors.append(
                    f"env {env_id}: simulation step {previous[2]} -> {simulation_step}"
                )
            if episode_id == previous[0]:
                if episode_step != previous[1] + 1 or previous[3]:
                    continuity_errors.append(
                        f"env {env_id} episode {episode_id}: step {previous[1]} -> {episode_step}"
                    )
            elif not (
                episode_id == previous[0] + 1 and episode_step == 0 and previous[3]
            ):
                continuity_errors.append(
                    f"env {env_id}: invalid episode boundary {previous[0]} -> {episode_id}"
                )
        last_by_env[env_id] = (episode_id, episode_step, simulation_step, reset)

    def coverage(masks):
        return {
            name: {"rows": int(mask.sum()), "fraction": float(mask.mean())}
            for name, mask in masks.items()
        }

    inspection = {
        "rows": count,
        "motion_threshold_mps_or_radps": threshold,
        "commanded_coverage": coverage(command_masks),
        "achieved_coverage": coverage(actual_masks),
        "command_target_transitions": command_transitions,
        "command_ranges": {
            "vx_mps": [float(command[:, 0].min()), float(command[:, 0].max())],
            "vy_mps": [float(command[:, 1].min()), float(command[:, 1].max())],
            "yaw_rate_radps": [float(command[:, 2].min()), float(command[:, 2].max())],
            "heading_target_rad": [float(command[:, 3].min()), float(command[:, 3].max())],
        },
        "episode_boundary_continuity": {
            "pass": not continuity_errors,
            "error_count": len(continuity_errors),
            "first_errors": continuity_errors[:20],
        },
        "map_summary": base_metrics["map_metrics_on_common_valid_cells"],
        "velocity_summary": base_metrics["live_velocity_error"],
        "configuration_seed": configuration["seed"],
    }
    write_json(experiment_dir / "inspection.json", inspection)

    # Pick an episode with common map cells and as many transitions as possible.
    candidate_keys = [
        key
        for key, indices in group_indices.items()
        if np.any(data["common_valid_count"][indices] > 0)
    ]
    representative_key = max(
        candidate_keys,
        key=lambda key: (group_transition_count[key], len(group_indices[key])),
    )
    indices = np.asarray(group_indices[representative_key], dtype=np.int64)
    time_axis = np.arange(len(indices)) * float(configuration["control_dt_s"])
    figure, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True, constrained_layout=True)
    for component, name in enumerate(("vx", "vy")):
        axes[0].plot(time_axis, velocity[indices, component], label=f"sim {name}")
        axes[0].plot(
            time_axis,
            data["predicted_velocity_xy"][indices, component],
            "--",
            label=f"pred {name}",
        )
        axes[0].step(
            time_axis,
            command[indices, component],
            where="post",
            alpha=0.55,
            label=f"cmd {name}",
        )
    axes[0].set_ylabel("linear velocity (m/s)")
    axes[0].legend(ncol=3)
    axes[1].plot(time_axis, data["yaw_rate"][indices], label="actual yaw rate")
    axes[1].step(
        time_axis, command[indices, 2], where="post", label="command yaw rate", alpha=0.7
    )
    axes[1].set_ylabel("yaw rate (rad/s)")
    axes[1].legend()
    axes[2].plot(time_axis, data["reference_rmse"][indices], label="reference RMSE")
    axes[2].plot(time_axis, data["estimator_rmse"][indices], label="estimator RMSE")
    axes[2].set_ylabel("map RMSE (m)")
    axes[2].legend()
    axes[3].plot(time_axis, data["reference_valid_count"][indices] / 66.0, label="reference")
    axes[3].plot(time_axis, data["estimator_valid_count"][indices] / 66.0, label="estimator")
    axes[3].plot(time_axis, data["common_valid_count"][indices] / 66.0, label="common")
    axes[3].set(xlabel="episode time (s)", ylabel="valid coverage")
    axes[3].legend()
    for axis in axes:
        axis.grid(True, alpha=0.25)
    figure.suptitle(
        f"env {representative_key[0]} episode {representative_key[1]}: commands and paired maps"
    )
    plot_path = experiment_dir / "movement_map_traces.png"
    figure.savefig(plot_path, dpi=150)
    plt.close(figure)
    print(json.dumps(inspection, indent=2, sort_keys=True))
    print(f"Plot: {plot_path}")
    return not continuity_errors


if __name__ == "__main__":
    raise SystemExit(0 if inspect(parse_args().experiment_dir) else 1)
