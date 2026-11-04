#!/usr/bin/env python3
"""Inspect a chunked MGDP velocity-estimation dataset."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path, help="Directory containing metadata.json and chunk_*.npz")
    parser.add_argument("--env-id", type=int, default=None, help="Environment to use for the plot")
    parser.add_argument("--episode-id", type=int, default=None, help="Episode to use for the plot")
    parser.add_argument("--plot", type=Path, default=None, help="Plot output path (default: DATASET/velocity_episode.png)")
    parser.add_argument("--no-plot", action="store_true", help="Run checks without producing a plot")
    return parser.parse_args()


def inspect(dataset_dir: Path, plot_path: Path = None, plot_env=None, plot_episode=None, make_plot=True):
    metadata_path = dataset_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing metadata: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)

    chunks = sorted(dataset_dir.glob("chunk_*.npz"))
    if not chunks:
        raise FileNotFoundError(f"No chunk_*.npz files found in {dataset_dir}")

    schema = metadata["schema"]
    sample_counts = defaultdict(int)
    episodes = defaultdict(set)
    float_finite = {name: True for name, spec in schema.items() if spec["dtype"].startswith("float")}
    observed_shapes = {}
    velocity_min = np.full(3, np.inf, dtype=np.float64)
    velocity_max = np.full(3, -np.inf, dtype=np.float64)
    command_min = np.full(4, np.inf, dtype=np.float64)
    command_max = np.full(4, -np.inf, dtype=np.float64)
    command_target_changes = defaultdict(int)
    last_command_target = {}
    rounded_command_targets = set()
    command_coverage = defaultdict(int)
    continuity_errors = []
    boundary_errors = []
    last_by_env = {}
    total_samples = 0
    chosen_plot_key = None
    plot_time = []
    plot_velocity = []
    plot_command = []
    velocity_samples = []
    command_samples = []
    episode_stats = {}
    asset_counts = defaultdict(int)

    for chunk_path in chunks:
        with np.load(chunk_path, allow_pickle=False) as chunk:
            missing = sorted(set(schema) - set(chunk.files))
            if missing:
                raise ValueError(f"{chunk_path.name} is missing arrays: {missing}")
            # NpzFile indexing decompresses an array on every access. Materialize
            # each member once so per-row validation remains linear for large runs.
            arrays = {name: chunk[name] for name in schema}
            chunk_rows = len(arrays["env_id"])
            total_samples += chunk_rows

            for name, spec in schema.items():
                array = arrays[name]
                expected_tail = tuple(spec["shape"])
                if array.shape[1:] != expected_tail:
                    raise ValueError(
                        f"{chunk_path.name}:{name} has shape {array.shape}; "
                        f"expected (N, {expected_tail})"
                    )
                if len(array) != chunk_rows:
                    raise ValueError(f"{chunk_path.name}:{name} row count differs from env_id")
                if str(array.dtype) != spec["dtype"]:
                    raise ValueError(
                        f"{chunk_path.name}:{name} has dtype {array.dtype}; "
                        f"expected {spec['dtype']}"
                    )
                observed_shapes[name] = expected_tail
                if name in float_finite:
                    float_finite[name] &= bool(np.isfinite(array).all())

            labels = arrays["velocity_label"]
            if not np.array_equal(labels, arrays["base_lin_vel_body"]):
                boundary_errors.append(f"{chunk_path.name}: velocity_label differs from base_lin_vel_body")
            if labels.size:
                velocity_min = np.minimum(velocity_min, np.nanmin(labels, axis=0))
                velocity_max = np.maximum(velocity_max, np.nanmax(labels, axis=0))
            commands = arrays["movement_command"]
            velocity_samples.append(labels[:, :2].copy())
            command_samples.append(commands.copy())
            if commands.size:
                command_min = np.minimum(command_min, np.nanmin(commands, axis=0))
                command_max = np.maximum(command_max, np.nanmax(commands, axis=0))

            reconstructed_input = np.concatenate(
                (
                    arrays["projected_gravity"],
                    arrays["base_ang_vel_body"],
                    arrays["joint_pos"],
                    arrays["joint_vel"],
                    arrays["previous_action"],
                ),
                axis=1,
            )
            if not np.array_equal(reconstructed_input, arrays["estimator_input"]):
                boundary_errors.append(
                    f"{chunk_path.name}: estimator_input differs from documented components"
                )

            for row in range(chunk_rows):
                env_id = int(arrays["env_id"][row])
                episode_id = int(arrays["episode_id"][row])
                episode_step = int(arrays["episode_step"][row])
                simulator_episode_step = int(arrays["simulator_episode_step"][row])
                simulation_step = int(arrays["simulation_step"][row])
                simulation_time = float(arrays["simulation_time_s"][row])
                control_dt = float(arrays["control_dt_s"][row])
                reset = bool(arrays["reset"][row])
                episode_start = bool(arrays["episode_start"][row])
                episode_end = bool(arrays["episode_end"][row])
                terminated = bool(arrays["terminated"][row])
                truncated = bool(arrays["truncated"][row])
                command = commands[row]
                command_target = command[[0, 1, 3]]
                asset_index = int(arrays["robot_asset_index"][row])

                sample_counts[env_id] += 1
                episodes[env_id].add(episode_id)
                asset_counts[asset_index] += 1
                episode_key = (env_id, episode_id)
                stats = episode_stats.setdefault(
                    episode_key,
                    {
                        "samples": 0,
                        "control_dt": control_dt,
                        "ended": False,
                        "terminated": False,
                        "truncated": False,
                    },
                )
                stats["samples"] += 1
                stats["ended"] = episode_end
                stats["terminated"] = terminated
                stats["truncated"] = truncated
                previous_target = last_command_target.get(env_id)
                if previous_target is not None and not np.allclose(
                    command_target, previous_target, rtol=0.0, atol=1e-6
                ):
                    command_target_changes[env_id] += 1
                last_command_target[env_id] = command_target.copy()
                rounded_command_targets.add(tuple(np.round(command_target, decimals=5)))
                command_coverage["forward"] += int(command[0] > 1e-4)
                command_coverage["backward"] += int(command[0] < -1e-4)
                command_coverage["lateral"] += int(abs(command[1]) > 1e-4)
                command_coverage["turning"] += int(abs(command[2]) > 1e-4)
                command_coverage["translation_stop"] += int(
                    np.linalg.norm(command[:2]) <= 1e-4
                )
                command_coverage["full_stop"] += int(
                    np.linalg.norm(command[:2]) <= 1e-4 and abs(command[2]) <= 1e-4
                )
                if episode_start != (episode_step == 0):
                    boundary_errors.append(
                        f"env {env_id} episode {episode_id} step {episode_step}: bad episode_start"
                    )
                if episode_end != reset or reset != (terminated or truncated):
                    boundary_errors.append(
                        f"env {env_id} episode {episode_id} step {episode_step}: inconsistent reset flags"
                    )

                previous = last_by_env.get(env_id)
                if previous is not None:
                    if simulation_step != previous[2] + 1:
                        continuity_errors.append(
                            f"env {env_id}: simulation step {previous[2]} -> {simulation_step}"
                        )
                    if not np.isclose(simulation_time - previous[3], control_dt, rtol=1e-5, atol=1e-7):
                        continuity_errors.append(
                            f"env {env_id}: time {previous[3]:.9f} -> {simulation_time:.9f}"
                        )
                    if episode_id == previous[0]:
                        if episode_step != previous[1] + 1:
                            continuity_errors.append(
                                f"env {env_id} episode {episode_id}: step {previous[1]} -> {episode_step}"
                            )
                        if simulator_episode_step != previous[5] + 1:
                            continuity_errors.append(
                                f"env {env_id} episode {episode_id}: simulator episode step "
                                f"{previous[5]} -> {simulator_episode_step}"
                            )
                        if previous[4]:
                            boundary_errors.append(
                                f"env {env_id}: episode continued after reset at episode {episode_id} step {previous[1]}"
                            )
                    else:
                        if episode_id != previous[0] + 1 or episode_step != 0 or not previous[4]:
                            boundary_errors.append(
                                f"env {env_id}: invalid boundary episode {previous[0]} -> {episode_id}"
                            )
                        if simulator_episode_step != 1:
                            boundary_errors.append(
                                f"env {env_id} episode {episode_id}: first simulator episode "
                                f"step is {simulator_episode_step}, expected 1"
                            )
                last_by_env[env_id] = (
                    episode_id, episode_step, simulation_step, simulation_time, reset,
                    simulator_episode_step,
                )

                row_key = (env_id, episode_id)
                if chosen_plot_key is None:
                    env_matches = plot_env is None or env_id == plot_env
                    episode_matches = plot_episode is None or episode_id == plot_episode
                    if env_matches and episode_matches:
                        chosen_plot_key = row_key
                if row_key == chosen_plot_key:
                    plot_time.append(simulation_time)
                    plot_velocity.append(labels[row, :2].copy())
                    plot_command.append(command[:2].copy())

    all_velocity = np.concatenate(velocity_samples, axis=0)
    all_commands = np.concatenate(command_samples, axis=0)
    planar_speed = np.linalg.norm(all_velocity, axis=1)
    motion_threshold = 0.1
    achieved_masks = {
        "forward": all_velocity[:, 0] > motion_threshold,
        "backward": all_velocity[:, 0] < -motion_threshold,
        "left": all_velocity[:, 1] > motion_threshold,
        "right": all_velocity[:, 1] < -motion_threshold,
        "near_stationary": planar_speed <= motion_threshold,
    }
    command_masks = {
        "forward": all_commands[:, 0] > motion_threshold,
        "backward": all_commands[:, 0] < -motion_threshold,
        "left": all_commands[:, 1] > motion_threshold,
        "right": all_commands[:, 1] < -motion_threshold,
        "translation_stop": np.linalg.norm(all_commands[:, :2], axis=1) <= 1e-4,
    }

    print(f"Dataset: {dataset_dir}")
    print(f"Complete: {metadata.get('complete', False)}")
    print(f"Samples: {total_samples} (metadata: {metadata.get('sample_count')})")
    print(f"Chunks: {len(chunks)}")
    print("Per-environment counts:")
    for env_id in sorted(sample_counts):
        print(
            f"  env {env_id}: {sample_counts[env_id]} samples, "
            f"{len(episodes[env_id])} episodes"
        )

    print("Arrays:")
    for name, spec in schema.items():
        full_shape = (total_samples,) + tuple(observed_shapes[name])
        finite_text = ""
        if name in float_finite:
            finite_text = f", finite={float_finite[name]}"
        print(
            f"  {name}: shape={full_shape}, dtype={spec['dtype']}, "
            f"units={spec.get('units', 'n/a')}{finite_text}"
        )

    component_names = ("vx", "vy", "vz")
    print("Body-frame velocity ranges:")
    for index, name in enumerate(component_names):
        print(f"  {name}: [{velocity_min[index]:.6f}, {velocity_max[index]:.6f}] m/s")
    quantile_probabilities = np.asarray([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    print("Actual body-frame velocity quantiles (m/s):")
    for index, name in enumerate(("vx", "vy")):
        values = np.quantile(all_velocity[:, index], quantile_probabilities)
        formatted = ", ".join(
            f"p{int(probability * 100):02d}={value:.4f}"
            for probability, value in zip(quantile_probabilities, values)
        )
        print(f"  {name}: {formatted}")
    print(f"Achieved-motion coverage (threshold: 0.1 m/s; N={total_samples}):")
    for name in ("forward", "backward", "left", "right", "near_stationary"):
        count = int(achieved_masks[name].sum())
        print(f"  {name}: {count} rows ({count / total_samples:.2%})")
    print("Commanded-motion coverage (direction threshold: 0.1 m/s; stop <= 1e-4 m/s):")
    for name in ("forward", "backward", "left", "right", "translation_stop"):
        count = int(command_masks[name].sum())
        print(f"  {name}: {count} rows ({count / total_samples:.2%})")
    commanded_right = command_masks["right"]
    if commanded_right.any():
        right_values = all_velocity[commanded_right, 1]
        tracking_fraction = float((right_values < -motion_threshold).mean())
        print(
            "Rightward tracking (command vy < -0.1 m/s): "
            f"{commanded_right.sum()} rows, actual vy mean={right_values.mean():.4f}, "
            f"median={np.median(right_values):.4f}, "
            f"actual-right fraction={tracking_fraction:.2%}"
        )

    command_names = ("vx", "vy", "yaw_rate", "heading_target")
    command_units = ("m/s", "m/s", "rad/s", "rad")
    print("Recorded movement-command ranges:")
    for index, name in enumerate(command_names):
        print(
            f"  {name}: [{command_min[index]:.6f}, {command_max[index]:.6f}] "
            f"{command_units[index]}"
        )
    print(
        f"Command targets: {len(rounded_command_targets)} unique rounded targets, "
        f"{sum(command_target_changes.values())} per-env target transitions"
    )
    print(
        "Command coverage rows: "
        + ", ".join(
            f"{name}={command_coverage[name]}"
            for name in (
                "forward", "backward", "lateral", "turning",
                "translation_stop", "full_stop",
            )
        )
    )
    completed_episodes = [stats for stats in episode_stats.values() if stats["ended"]]
    partial_episodes = [stats for stats in episode_stats.values() if not stats["ended"]]
    completed_lengths = np.asarray(
        [stats["samples"] * stats["control_dt"] for stats in completed_episodes],
        dtype=np.float64,
    )
    print("Episodes:")
    print(
        f"  total={len(episode_stats)}, completed={len(completed_episodes)}, "
        f"partial_at_collection_end={len(partial_episodes)}"
    )
    print(
        f"  timeout={sum(stats['truncated'] for stats in completed_episodes)}, "
        f"fall/contact termination={sum(stats['terminated'] for stats in completed_episodes)}"
    )
    if completed_lengths.size:
        print(
            "  completed recorded lengths: "
            f"min={completed_lengths.min():.3f}s, "
            f"median={np.median(completed_lengths):.3f}s, "
            f"max={completed_lengths.max():.3f}s"
        )
    asset_names = metadata.get("environment", {}).get("asset_names", [])
    print("Robot/asset coverage:")
    for asset_index in sorted(asset_counts):
        asset_name = asset_names[asset_index] if asset_index < len(asset_names) else "unknown"
        print(f"  asset {asset_index} ({asset_name}): {asset_counts[asset_index]} rows")
    terrain_fields = sorted(name for name in schema if "terrain" in name)
    if terrain_fields:
        print(f"Terrain coverage fields recorded: {', '.join(terrain_fields)}")
    else:
        print("Terrain coverage: not recorded in this dataset schema")

    nonfinite = [name for name, finite in float_finite.items() if not finite]
    count_ok = total_samples == metadata.get("sample_count")
    print(f"NaN/Inf checks: {'PASS' if not nonfinite else 'FAIL: ' + ', '.join(nonfinite)}")
    print(f"Timestamp/step continuity: {'PASS' if not continuity_errors else 'FAIL'}")
    print(f"Reset boundaries: {'PASS' if not boundary_errors else 'FAIL'}")
    print(f"Metadata sample count: {'PASS' if count_ok else 'FAIL'}")
    for error in (continuity_errors + boundary_errors)[:20]:
        print(f"  ERROR: {error}")
    if len(continuity_errors) + len(boundary_errors) > 20:
        print("  ... additional errors omitted")

    if make_plot:
        if chosen_plot_key is None:
            raise ValueError(
                f"No episode matches env_id={plot_env}, episode_id={plot_episode}"
            )
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        velocities = np.asarray(plot_velocity)
        commands_for_plot = np.asarray(plot_command)
        times = np.asarray(plot_time)
        times -= times[0]
        figure, axis = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
        axis.plot(times, velocities[:, 0], label="vx (body)")
        axis.plot(times, velocities[:, 1], label="vy (body)")
        axis.plot(times, commands_for_plot[:, 0], "--", alpha=0.6, label="command vx")
        axis.plot(times, commands_for_plot[:, 1], "--", alpha=0.6, label="command vy")
        axis.set_xlabel("Episode time from first recorded sample (s)")
        axis.set_ylabel("Velocity (m/s)")
        axis.set_title(f"env {chosen_plot_key[0]}, episode {chosen_plot_key[1]}")
        axis.grid(True, alpha=0.3)
        axis.legend()
        plot_path = plot_path or dataset_dir / "velocity_episode.png"
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(plot_path, dpi=140)
        plt.close(figure)
        print(f"Plot: {plot_path}")

        distribution_path = plot_path.with_name("velocity_distribution.png")
        figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
        axes[0].hist(all_velocity[:, 0], bins=100, density=True)
        axes[0].set(title="Actual body vx", xlabel="m/s", ylabel="density")
        axes[1].hist(all_velocity[:, 1], bins=100, density=True)
        axes[1].set(title="Actual body vy", xlabel="m/s", ylabel="density")
        axes[2].hexbin(
            all_velocity[:, 0], all_velocity[:, 1], gridsize=60, bins="log", mincnt=1
        )
        axes[2].set(title="Actual planar velocity", xlabel="vx (m/s)", ylabel="vy (m/s)")
        for plot_axis in axes:
            plot_axis.grid(True, alpha=0.2)
        figure.savefig(distribution_path, dpi=140)
        plt.close(figure)
        print(f"Distribution plot: {distribution_path}")

    return not nonfinite and not continuity_errors and not boundary_errors and count_ok


def main():
    args = parse_args()
    ok = inspect(
        args.dataset_dir,
        plot_path=args.plot,
        plot_env=args.env_id,
        plot_episode=args.episode_id,
        make_plot=not args.no_plot,
    )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
