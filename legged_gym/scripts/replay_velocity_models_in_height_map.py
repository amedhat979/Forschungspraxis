#!/usr/bin/env python3
"""Replay several frozen velocity estimators through one recorded paired map trace."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from analyze_velocity_coverage_mechanism import WarpReplay
from legged_gym.velocity_estimator import load_velocity_estimator


THRESHOLD = 0.1


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout-dir", type=Path, required=True)
    parser.add_argument("--original-checkpoint", type=Path, required=True)
    parser.add_argument("--control-checkpoint", type=Path, required=True)
    parser.add_argument("--displacement-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def predict(model, features, resets, device):
    hidden = None
    output = []
    model.eval()
    with torch.inference_mode():
        for row in range(len(features)):
            value, hidden = model.step(
                torch.from_numpy(features[row : row + 1]).to(device), hidden
            )
            output.append(value.cpu().numpy()[0])
            if resets[row]:
                hidden.zero_()
    return np.asarray(output, np.float32)


def replay_model(trace, replay, velocity, dt):
    confidence = trace["estimator_pre_confidence"][0].copy()
    height = trace["estimator_pre_height"][0].copy()
    confidence_rows, height_rows = [], []
    for row in range(len(velocity)):
        if bool(trace["reset"][row]):
            confidence.fill(0.0)
            height.fill(0.0)
        _, _, confidence, height, _ = replay.step(
            confidence, height, velocity[row] * dt,
            trace["estimator_applied_yaw_update"][row],
            trace["estimator_delta_root_z"][row],
            bool(trace["camera_fused"][row]), trace["front_height"][row],
            trace["front_valid"][row],
        )
        confidence_rows.append(confidence.copy())
        height_rows.append(height.copy())
    return np.asarray(confidence_rows), np.asarray(height_rows)


def metrics(height, confidence, reference_height, reference_confidence, truth):
    finite = np.isfinite(truth) & np.isfinite(height)
    valid = finite & (confidence > THRESHOLD)
    reference_valid = np.isfinite(reference_height) & np.isfinite(truth) & (
        reference_confidence > THRESHOLD
    )
    common = valid & reference_valid
    error = (height - truth)[valid].astype(np.float64)
    model_common_error = (height - truth)[common].astype(np.float64)
    reference_common_error = (reference_height - truth)[common].astype(np.float64)
    return {
        "coverage": float(valid.mean()),
        "frames_with_any_coverage": int(np.any(valid, axis=(1, 2)).sum()),
        "accepted_cells": int(valid.sum()),
        "accepted_height_mae_m": float(np.mean(np.abs(error))) if len(error) else None,
        "accepted_height_rmse_m": float(np.sqrt(np.mean(error ** 2))) if len(error) else None,
        "common_cells": int(common.sum()),
        "common_frames": int(np.any(common, axis=(1, 2)).sum()),
        "model_common_height_mae_m": float(np.mean(np.abs(model_common_error))) if len(model_common_error) else None,
        "model_common_height_rmse_m": float(np.sqrt(np.mean(model_common_error ** 2))) if len(model_common_error) else None,
        "reference_common_height_mae_m": float(np.mean(np.abs(reference_common_error))) if len(reference_common_error) else None,
        "reference_common_height_rmse_m": float(np.sqrt(np.mean(reference_common_error ** 2))) if len(reference_common_error) else None,
        "common_rmse_delta_model_minus_reference_m": (
            float(np.sqrt(np.mean(model_common_error ** 2)) - np.sqrt(np.mean(reference_common_error ** 2)))
            if len(model_common_error) else None
        ),
        "valid_mask": valid,
    }


def main():
    args = parse_args()
    rollout_dir = args.rollout_dir.resolve()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    configuration = json.loads((rollout_dir / "configuration.json").read_text())
    trace = load_npz(rollout_dir / "mechanism_trace.npz")
    rollout = load_npz(rollout_dir / "rollout.npz")
    env_id = int(trace["env_id"][0])
    env_rows = np.flatnonzero(rollout["env_id"] == env_id)
    if len(env_rows) != len(trace["env_id"]):
        raise ValueError("Trace and selected rollout environment have different lengths")
    for name in ("episode_id", "episode_step", "reset"):
        if not np.array_equal(trace[name], rollout[name][env_rows]):
            raise ValueError(f"Trace/rollout row mismatch for {name}")
    truth = rollout["true_below_height"][env_rows]
    reference_height = trace["reference_post_height"][:, :6]
    reference_confidence = trace["reference_post_confidence"][:, :6]
    dt = float(configuration["control_dt_s"])
    replay = WarpReplay(configuration)
    device = torch.device(args.device)

    checkpoint_paths = {
        "original_baseline": args.original_checkpoint.resolve(),
        "long_window_velocity_control": args.control_checkpoint.resolve(),
        "displacement_loss": args.displacement_checkpoint.resolve(),
    }
    models, velocities, states = {}, {}, {}
    for name, path in checkpoint_paths.items():
        model, _ = load_velocity_estimator(path, device)
        models[name] = model
        velocities[name] = predict(model, trace["estimator_input"], trace["reset"], device)
        confidence, height = replay_model(trace, replay, velocities[name], dt)
        states[name] = {"confidence": confidence, "height": height}

    replay_checks = {
        "original_velocity_max_abs_mps": float(np.max(np.abs(
            velocities["original_baseline"] - trace["estimator_applied_velocity_xy"]
        ))),
        "original_confidence_max_abs": float(np.max(np.abs(
            states["original_baseline"]["confidence"] - trace["estimator_post_confidence"]
        ))),
        "original_height_max_abs_m": float(np.max(np.abs(
            states["original_baseline"]["height"] - trace["estimator_post_height"]
        ))),
    }
    replay_checks["pass"] = bool(
        replay_checks["original_velocity_max_abs_mps"] <= 1e-6
        and replay_checks["original_confidence_max_abs"] <= 2e-5
        and replay_checks["original_height_max_abs_m"] <= 2e-5
    )
    if not replay_checks["pass"]:
        raise RuntimeError(f"Original-estimator replay failed: {replay_checks}")

    reference_valid = np.isfinite(truth) & np.isfinite(reference_height) & (
        reference_confidence > THRESHOLD
    )
    reference_error = (reference_height - truth)[reference_valid].astype(np.float64)
    reference_summary = {
        "coverage": float(reference_valid.mean()),
        "frames_with_any_coverage": int(np.any(reference_valid, axis=(1, 2)).sum()),
        "accepted_cells": int(reference_valid.sum()),
        "accepted_height_mae_m": float(np.mean(np.abs(reference_error))),
        "accepted_height_rmse_m": float(np.sqrt(np.mean(reference_error ** 2))),
    }
    summaries = {}
    masks = {}
    simulator_velocity = trace["reference_applied_velocity_xy"]
    for name in checkpoint_paths:
        item = metrics(states[name]["height"][:, :6], states[name]["confidence"][:, :6],
                       reference_height, reference_confidence, truth)
        masks[name] = item.pop("valid_mask")
        item["coverage_deficit_vs_simulator_percentage_points"] = (
            item["coverage"] - reference_summary["coverage"]
        ) * 100.0
        velocity_error = velocities[name] - simulator_velocity
        item["velocity"] = {
            "vx_mae_mps": float(np.mean(np.abs(velocity_error[:, 0]))),
            "vx_rmse_mps": float(np.sqrt(np.mean(velocity_error[:, 0] ** 2))),
            "vx_bias_mps": float(np.mean(velocity_error[:, 0])),
            "vy_mae_mps": float(np.mean(np.abs(velocity_error[:, 1]))),
            "vy_rmse_mps": float(np.sqrt(np.mean(velocity_error[:, 1] ** 2))),
            "vy_bias_mps": float(np.mean(velocity_error[:, 1])),
        }
        summaries[name] = item

    time = trace["episode_step"] * dt
    figure, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True, constrained_layout=True)
    axes[0].plot(time, simulator_velocity[:, 0], label="simulator", linewidth=1)
    for name in checkpoint_paths:
        axes[0].plot(time, velocities[name][:, 0], label=name, alpha=.7)
    axes[0].set_ylabel("vx (m/s)"); axes[0].legend(ncol=2, fontsize=7); axes[0].grid(alpha=.2)
    axes[1].plot(time, simulator_velocity[:, 1], label="simulator", linewidth=1)
    for name in checkpoint_paths:
        axes[1].plot(time, velocities[name][:, 1], label=name, alpha=.7)
    axes[1].set_ylabel("vy (m/s)"); axes[1].legend(ncol=2, fontsize=7); axes[1].grid(alpha=.2)
    axes[2].plot(time, reference_valid.sum((1, 2)), label="simulator map")
    for name in checkpoint_paths:
        axes[2].plot(time, masks[name].sum((1, 2)), label=name, alpha=.8)
    axes[2].set_ylabel("valid below cells"); axes[2].legend(ncol=2, fontsize=8); axes[2].grid(alpha=.2)
    for name in checkpoint_paths:
        axes[3].plot(time, masks[name].sum((1, 2)) - reference_valid.sum((1, 2)), label=name)
    axes[3].axhline(0, color="black", linewidth=.8)
    axes[3].set(xlabel="episode time (s; resets return to zero)", ylabel="cell difference")
    axes[3].legend(fontsize=8); axes[3].grid(alpha=.2)
    figure.savefig(output / "recorded_rollout_velocity_and_coverage.png", dpi=160)
    plt.close(figure)

    result = {
        "evaluation_status": "development replay on a previously analyzed seed/configuration; one traced environment",
        "threshold": "strict confidence > 0.1",
        "rollout": str(rollout_dir), "seed": configuration["seed"],
        "rows": int(len(trace["env_id"])), "simulation_time_s": float(len(trace["env_id"]) * dt),
        "episodes": int(len(np.unique(trace["episode_id"]))),
        "replay_agreement": replay_checks,
        "simulator_velocity_map": reference_summary,
        "models": summaries,
        "checkpoints": {name: {"path": str(path), "sha256": sha256(path)} for name, path in checkpoint_paths.items()},
        "scope": "All models receive the same recorded 42D inputs; all map replays receive identical scans, yaw, root-height deltas, resets, and terrain truth.",
    }
    write_json(output / "map_replay_metrics.json", result)
    write_json(output / "configuration.json", {
        "source_configuration": configuration,
        "threshold": THRESHOLD,
        "checkpoint_paths": {name: str(path) for name, path in checkpoint_paths.items()},
        "map_equations": "existing bilinear inverse warp and front fusion, replayed from continuous confidence",
    })
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
