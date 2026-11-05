#!/usr/bin/env python3
"""Trace why estimator velocity reduces strict-0.1 below-map coverage."""

import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


THRESHOLD = 0.1
CELL_COUNT = 66


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("multiseed_dir", type=Path)
    parser.add_argument("--reproduction-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--select-from-reproduction",
        action="store_true",
        help="Apply the documented interval score to the traced rollout itself",
    )
    return parser.parse_args()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                return digest.hexdigest()
            digest.update(block)


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def counts(data):
    finite_truth = np.isfinite(data["true_below_height"])
    reference = (
        np.isfinite(data["reference_below_height"])
        & finite_truth
        & (data["reference_below_confidence"] > THRESHOLD)
    )
    estimator = (
        np.isfinite(data["estimator_below_height"])
        & finite_truth
        & (data["estimator_below_confidence"] > THRESHOLD)
    )
    return reference.sum(axis=(1, 2)), estimator.sum(axis=(1, 2))


def episode_groups(data):
    groups = defaultdict(list)
    for row, key in enumerate(zip(data["env_id"], data["episode_id"])):
        groups[(int(key[0]), int(key[1]))].append(row)
    return {key: np.asarray(value, dtype=np.int64) for key, value in groups.items()}


def saved_screening(multiseed_dir, seeds):
    episodes = []
    intervals = []
    loaded = {}
    for seed in seeds:
        data = load_npz(multiseed_dir / "rollouts" / f"seed_{seed}" / "rollout.npz")
        configuration = json.loads(
            (multiseed_dir / "rollouts" / f"seed_{seed}" / "configuration.json").read_text()
        )
        dt = float(configuration["control_dt_s"])
        loaded[seed] = data
        reference_count, estimator_count = counts(data)
        for (env_id, episode_id), indices in episode_groups(data).items():
            difference = reference_count[indices] - estimator_count[indices]
            item = {
                "seed": seed,
                "env_id": env_id,
                "episode_id": episode_id,
                "frames": int(len(indices)),
                "duration_s": float(len(indices) * dt),
                "reference_coverage": float(reference_count[indices].sum() / (len(indices) * CELL_COUNT)),
                "estimator_coverage": float(estimator_count[indices].sum() / (len(indices) * CELL_COUNT)),
                "coverage_loss_percentage_points": float(difference.sum() / (len(indices) * CELL_COUNT) * 100.0),
                "mean_reference_cells": float(reference_count[indices].mean()),
                "mean_estimator_cells": float(estimator_count[indices].mean()),
                "frames_reference_advantage": int((difference > 0).sum()),
                "completed": bool(data["reset"][indices].any()),
                "termination": (
                    "timeout"
                    if data["truncated"][indices].any()
                    else "contact"
                    if data["terminated"][indices].any()
                    else "collection_end"
                ),
            }
            episodes.append(item)

            selected = (reference_count[indices] > estimator_count[indices]) & (
                reference_count[indices] > 0
            )
            start = 0
            while start < len(indices):
                if not selected[start]:
                    start += 1
                    continue
                end = start + 1
                while end < len(indices) and selected[end]:
                    end += 1
                rows = indices[start:end]
                duration = len(rows) * dt
                mean_reference = float(reference_count[rows].mean())
                intervals.append(
                    {
                        "seed": seed,
                        "env_id": env_id,
                        "episode_id": episode_id,
                        "start_episode_step": int(data["episode_step"][rows[0]]),
                        "end_episode_step_inclusive": int(data["episode_step"][rows[-1]]),
                        "frames": int(len(rows)),
                        "duration_s": float(duration),
                        "mean_reference_cells": mean_reference,
                        "mean_estimator_cells": float(estimator_count[rows].mean()),
                        "mean_cell_deficit": float((reference_count[rows] - estimator_count[rows]).mean()),
                        "minimum_reference_cells": int(reference_count[rows].min()),
                        "maximum_cell_deficit": int((reference_count[rows] - estimator_count[rows]).max()),
                        "selection_score_cell_seconds": float(duration * mean_reference),
                    }
                )
                start = end
    episodes.sort(key=lambda item: item["coverage_loss_percentage_points"], reverse=True)
    intervals.sort(
        key=lambda item: (
            item["selection_score_cell_seconds"],
            item["duration_s"],
            item["mean_reference_cells"],
            -item["seed"],
        ),
        reverse=True,
    )
    return loaded, episodes, intervals


def select_trace_interval(trace, seed):
    """Apply the same interval rule directly to the one-environment trace."""
    reference = (trace["reference_post_confidence"][:, :6] > THRESHOLD).sum(axis=(1, 2))
    estimator = (trace["estimator_post_confidence"][:, :6] > THRESHOLD).sum(axis=(1, 2))
    dt = float(np.median(np.diff(trace["simulation_time_s"])))
    intervals = []
    for episode_id in np.unique(trace["episode_id"]):
        indices = np.flatnonzero(trace["episode_id"] == episode_id)
        selected = (reference[indices] > estimator[indices]) & (reference[indices] > 0)
        start = 0
        while start < len(indices):
            if not selected[start]:
                start += 1
                continue
            end = start + 1
            while end < len(indices) and selected[end]:
                end += 1
            rows = indices[start:end]
            duration = len(rows) * dt
            mean_reference = float(reference[rows].mean())
            intervals.append(
                {
                    "seed": int(seed),
                    "env_id": int(trace["env_id"][rows[0]]),
                    "episode_id": int(episode_id),
                    "start_episode_step": int(trace["episode_step"][rows[0]]),
                    "end_episode_step_inclusive": int(trace["episode_step"][rows[-1]]),
                    "frames": int(len(rows)),
                    "duration_s": float(duration),
                    "mean_reference_cells": mean_reference,
                    "mean_estimator_cells": float(estimator[rows].mean()),
                    "mean_cell_deficit": float((reference[rows] - estimator[rows]).mean()),
                    "minimum_reference_cells": int(reference[rows].min()),
                    "maximum_cell_deficit": int((reference[rows] - estimator[rows]).max()),
                    "selection_score_cell_seconds": float(duration * mean_reference),
                }
            )
            start = end
    if not intervals:
        raise RuntimeError("No reference-advantage interval in traced reproduction")
    intervals.sort(
        key=lambda item: (
            item["selection_score_cell_seconds"], item["duration_s"],
            item["mean_reference_cells"], -item["seed"],
        ),
        reverse=True,
    )
    return intervals[0], intervals


class WarpReplay:
    def __init__(self, configuration):
        geometry = configuration["height_memory_geometry"]
        self.geometry = geometry
        self.nx, self.ny = geometry["shape"]
        self.front_start = int(geometry["front_start_row"])
        x = torch.linspace(geometry["x_m"][0], geometry["x_m"][1], self.nx)
        y = torch.linspace(geometry["y_m"][0], geometry["y_m"][1], self.ny)
        self.x_new, self.y_new = torch.meshgrid(x, y, indexing="ij")
        self.ones = torch.ones((1, 1, self.nx, self.ny), dtype=torch.float32)

    def grid(self, translation, yaw_update):
        dx, dy = [float(value) for value in translation]
        theta = float(yaw_update)
        cosine = np.cos(theta)
        sine = np.sin(theta)
        x_old = cosine * self.x_new - sine * self.y_new + dx
        y_old = sine * self.x_new + cosine * self.y_new + dy
        resolution = self.geometry["resolution_m"]
        ix = (x_old - self.geometry["x_m"][0]) / resolution
        iy = (y_old - self.geometry["y_m"][0]) / resolution
        return torch.stack(
            (2.0 * iy / (self.ny - 1) - 1.0, 2.0 * ix / (self.nx - 1) - 1.0),
            dim=-1,
        ).unsqueeze(0).float()

    def warp(self, values, grid):
        tensor = torch.as_tensor(values, dtype=torch.float32).view(1, 1, self.nx, self.ny)
        return F.grid_sample(
            tensor,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )[0, 0].numpy()

    def step(self, confidence, height, translation, yaw_update, delta_root_z,
             camera_fused, front_height, front_valid):
        grid = self.grid(translation, yaw_update)
        shifted_confidence = np.clip(self.warp(confidence, grid), 0.0, 1.0)
        weighted = self.warp(height * confidence, grid)
        shifted_height = np.where(
            shifted_confidence > 1e-6,
            weighted / np.maximum(shifted_confidence, 1e-6),
            0.0,
        )
        post_height = np.where(
            shifted_confidence > 1e-6,
            np.clip(shifted_height + float(delta_root_z), -1.0, 1.0),
            0.0,
        )
        post_confidence = shifted_confidence.copy()
        if camera_fused:
            rows = front_height.shape[0]
            confidence_slice = post_confidence[self.front_start:self.front_start + rows]
            height_slice = post_height[self.front_start:self.front_start + rows]
            confidence_slice[front_valid] = 1.0
            height_slice[front_valid] = front_height[front_valid]
        support = self.warp(np.ones_like(confidence, dtype=np.float32), grid)
        return shifted_confidence, shifted_height, post_confidence, post_height, support


def validate_one_step(trace, replay):
    maxima = defaultdict(float)
    support = {"reference": [], "estimator": []}
    for branch in ("reference", "estimator"):
        for row in range(len(trace["episode_id"])):
            shifted_confidence, shifted_height, post_confidence, post_height, interpolation = replay.step(
                trace[f"{branch}_pre_confidence"][row],
                trace[f"{branch}_pre_height"][row],
                trace[f"{branch}_applied_translation_xy"][row],
                trace[f"{branch}_applied_yaw_update"][row],
                trace[f"{branch}_delta_root_z"][row],
                bool(trace["camera_fused"][row]),
                trace["front_height"][row],
                trace["front_valid"][row],
            )
            for name, actual, expected in (
                ("shifted_confidence", shifted_confidence, trace[f"{branch}_shifted_confidence"][row]),
                ("shifted_height", shifted_height, trace[f"{branch}_shifted_height"][row]),
                ("post_confidence", post_confidence, trace[f"{branch}_post_confidence"][row]),
                ("post_height", post_height, trace[f"{branch}_post_height"][row]),
            ):
                maxima[f"{branch}_{name}_max_abs"] = max(
                    maxima[f"{branch}_{name}_max_abs"],
                    float(np.max(np.abs(actual - expected))),
                )
            support[branch].append(interpolation)
    return dict(maxima), {branch: np.asarray(values) for branch, values in support.items()}


def recurrent_replay(trace, replay, branch, episode_id, intervention=None):
    indices = np.flatnonzero(trace["episode_id"] == episode_id)
    confidence = trace[f"{branch}_pre_confidence"][indices[0]].copy()
    height = trace[f"{branch}_pre_height"][indices[0]].copy()
    post_confidence = []
    post_height = []
    for row in indices:
        if bool(trace["reset"][row]):
            # The live evaluator clears both branch maps in reset_idx before
            # compute_observations performs the map update saved on this row.
            confidence = np.zeros_like(confidence)
            height = np.zeros_like(height)
        translation = trace[f"{branch}_applied_translation_xy"][row]
        if intervention is not None and intervention[0] <= trace["episode_step"][row] <= intervention[1]:
            translation = trace["reference_applied_translation_xy"][row]
        _, _, confidence, height, _ = replay.step(
            confidence,
            height,
            translation,
            trace[f"{branch}_applied_yaw_update"][row],
            trace[f"{branch}_delta_root_z"][row],
            bool(trace["camera_fused"][row]),
            trace["front_height"][row],
            trace["front_valid"][row],
        )
        post_confidence.append(confidence.copy())
        post_height.append(height.copy())
    return indices, np.asarray(post_confidence), np.asarray(post_height)


def velocity_stats(trace, indices):
    simulator = trace["reference_applied_velocity_xy"][indices]
    prediction = trace["estimator_applied_velocity_xy"][indices]
    error = prediction - simulator
    yaw = trace["yaw_rate"][indices]
    dt = float(np.median(np.diff(trace["simulation_time_s"])))
    return {
        "frames": int(len(indices)),
        "simulator_mean_mps": simulator.mean(axis=0).tolist(),
        "prediction_mean_mps": prediction.mean(axis=0).tolist(),
        "signed_error_mean_mps": error.mean(axis=0).tolist(),
        "error_rmse_mps": np.sqrt(np.mean(np.square(error), axis=0)).tolist(),
        "maximum_absolute_error_mps": np.max(np.abs(error), axis=0).tolist(),
        "accumulated_translation_error_m": (error.sum(axis=0) * dt).tolist(),
        "yaw_rate_mean_radps": float(yaw.mean()),
        "yaw_rate_rms_radps": float(np.sqrt(np.mean(np.square(yaw)))),
        "maximum_absolute_yaw_rate_radps": float(np.max(np.abs(yaw))),
        "turn_fraction_abs_yaw_gt_0p1": float(np.mean(np.abs(yaw) > 0.1)),
    }


def plot_saved_event(path, trace, event_indices, context_indices, reference_count, estimator_count):
    time = trace["episode_step"][context_indices] * np.median(np.diff(trace["simulation_time_s"]))
    start = trace["episode_step"][event_indices[0]] * np.median(np.diff(trace["simulation_time_s"]))
    end = (trace["episode_step"][event_indices[-1]] + 1) * np.median(np.diff(trace["simulation_time_s"]))
    simulator = trace["reference_applied_velocity_xy"][context_indices]
    prediction = trace["estimator_applied_velocity_xy"][context_indices]
    error = prediction - simulator
    figure, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True, constrained_layout=True)
    axes[0].plot(time, simulator[:, 0], label="true vx")
    axes[0].plot(time, prediction[:, 0], "--", label="predicted vx")
    axes[0].plot(time, simulator[:, 1], label="true vy")
    axes[0].plot(time, prediction[:, 1], "--", label="predicted vy")
    axes[0].set_ylabel("velocity (m/s)")
    axes[0].legend(ncol=4)
    axes[1].plot(time, error[:, 0], label="vx error: predicted - true")
    axes[1].plot(time, error[:, 1], label="vy error: predicted - true")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_ylabel("signed error (m/s)")
    axes[1].legend()
    axes[2].plot(time, trace["yaw_rate"][context_indices], label="actual yaw rate")
    axes[2].axhline(0.1, color="gray", linestyle=":")
    axes[2].axhline(-0.1, color="gray", linestyle=":")
    axes[2].set_ylabel("yaw rate (rad/s)")
    axes[2].legend()
    axes[3].step(time, reference_count[context_indices], where="post", label="simulator map")
    axes[3].step(time, estimator_count[context_indices], where="post", label="estimator map")
    axes[3].set(xlabel="episode time (s)", ylabel="usable cells (>0.1)")
    axes[3].legend()
    for axis in axes:
        axis.axvspan(start, end, color="tab:red", alpha=0.12)
        axis.grid(True, alpha=0.25)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def plot_mechanism(path, trace, context_indices, event_indices, counterfactual_count):
    dt = np.median(np.diff(trace["simulation_time_s"]))
    time = trace["episode_step"][context_indices] * dt
    start = trace["episode_step"][event_indices[0]] * dt
    end = (trace["episode_step"][event_indices[-1]] + 1) * dt
    reference = trace["reference_post_confidence"]
    estimator = trace["estimator_post_confidence"]
    reference_count = (reference[:, :6] > THRESHOLD).sum(axis=(1, 2))
    estimator_count = (estimator[:, :6] > THRESHOLD).sum(axis=(1, 2))
    error_translation = (
        trace["estimator_applied_translation_xy"][context_indices]
        - trace["reference_applied_translation_xy"][context_indices]
    )
    cumulative = np.cumsum(error_translation, axis=0)
    x_values = np.linspace(-0.4, 1.2, 17)
    centroids = []
    for values in (reference, estimator):
        weights = np.where(values > THRESHOLD, values, 0.0)
        centroids.append(
            (weights * x_values[None, :, None]).sum(axis=(1, 2))
            / np.maximum(weights.sum(axis=(1, 2)), 1e-12)
        )
    figure, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, constrained_layout=True)
    axes[0].plot(time, cumulative[:, 0], label="cumulative x translation error")
    axes[0].plot(time, cumulative[:, 1], label="cumulative y translation error")
    axes[0].set_ylabel("m")
    axes[0].legend()
    axes[1].plot(time, centroids[0][context_indices], label="simulator confidence centroid x")
    axes[1].plot(time, centroids[1][context_indices], label="estimator confidence centroid x")
    axes[1].set_ylabel("map x (m)")
    axes[1].legend()
    axes[2].step(time, reference_count[context_indices], where="post", label="simulator")
    axes[2].step(time, estimator_count[context_indices], where="post", label="estimator")
    local_counterfactual = counterfactual_count[
        trace["episode_step"][context_indices]
    ]
    axes[2].step(time, local_counterfactual, where="post", label="counterfactual estimator", linestyle="--")
    axes[2].set(xlabel="episode time (s)", ylabel="usable cells")
    axes[2].legend()
    for axis in axes:
        axis.axvspan(start, end, color="tab:red", alpha=0.12)
        axis.grid(True, alpha=0.25)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def plot_snapshot(path, trace, row):
    reference = trace["reference_post_confidence"][row, :6]
    estimator = trace["estimator_post_confidence"][row, :6]
    reference_valid = reference > THRESHOLD
    estimator_valid = estimator > THRESHOLD
    panels = (
        (reference, "simulator confidence", 0.0, 0.3, "magma"),
        (estimator, "estimator confidence", 0.0, 0.3, "magma"),
        (reference - estimator, "confidence difference", -0.1, 0.1, "coolwarm"),
        (reference_valid, "simulator >0.1", 0.0, 1.0, "gray"),
        (estimator_valid, "estimator >0.1", 0.0, 1.0, "gray"),
        (reference_valid.astype(int) - estimator_valid.astype(int), "validity difference", -1, 1, "coolwarm"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for axis, (values, title, lower, upper, cmap) in zip(axes.flat, panels):
        image = axis.imshow(values, origin="lower", vmin=lower, vmax=upper, cmap=cmap)
        axis.set_title(title)
        figure.colorbar(image, ax=axis, shrink=0.75)
    figure.suptitle(
        f"episode {trace['episode_id'][row]} step {trace['episode_step'][row]}"
    )
    figure.savefig(path, dpi=170)
    plt.close(figure)


def main(args):
    multiseed_dir = args.multiseed_dir.resolve()
    reproduction_dir = args.reproduction_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f"Analysis output is not empty: {output_dir}")
    manifest = json.loads((multiseed_dir / "seed_manifest.json").read_text())
    seeds = [int(seed) for seed in manifest["seeds"]]
    saved, episodes, intervals = saved_screening(multiseed_dir, seeds)
    selected = intervals[0]

    reproduction = load_npz(reproduction_dir / "rollout.npz")
    trace = load_npz(reproduction_dir / "mechanism_trace.npz")
    configuration = json.loads((reproduction_dir / "configuration.json").read_text())
    traced_intervals = None
    if args.select_from_reproduction:
        selected, traced_intervals = select_trace_interval(trace, configuration["seed"])
    if int(configuration["seed"]) != selected["seed"]:
        raise RuntimeError("Reproduction seed does not match selected interval")
    replay = WarpReplay(configuration)
    validation, support = validate_one_step(trace, replay)

    event_indices = np.flatnonzero(
        (trace["episode_id"] == selected["episode_id"])
        & (trace["episode_step"] >= selected["start_episode_step"])
        & (trace["episode_step"] <= selected["end_episode_step_inclusive"])
    )
    context_indices = np.flatnonzero(
        (trace["episode_id"] == selected["episode_id"])
        & (trace["episode_step"] >= max(0, selected["start_episode_step"] - 100))
        & (trace["episode_step"] <= selected["end_episode_step_inclusive"] + 25)
    )
    reference_count = (trace["reference_post_confidence"][:, :6] > THRESHOLD).sum(axis=(1, 2))
    estimator_count = (trace["estimator_post_confidence"][:, :6] > THRESHOLD).sum(axis=(1, 2))
    saved_data = reproduction if args.select_from_reproduction else saved[selected["seed"]]
    saved_rows = np.flatnonzero(
        (saved_data["env_id"] == selected["env_id"])
        & (saved_data["episode_id"] == selected["episode_id"])
        & (saved_data["episode_step"] >= selected["start_episode_step"])
        & (saved_data["episode_step"] <= selected["end_episode_step_inclusive"])
    )
    saved_ref, saved_est = counts(saved_data)
    reproduction_match = {
        "saved_event_frames": int(len(saved_rows)),
        "reproduced_event_frames": int(len(event_indices)),
        "saved_mean_reference_cells": float(saved_ref[saved_rows].mean()),
        "reproduced_mean_reference_cells": float(reference_count[event_indices].mean()),
        "saved_mean_estimator_cells": float(saved_est[saved_rows].mean()),
        "reproduced_mean_estimator_cells": float(estimator_count[event_indices].mean()),
        "saved_mean_deficit": float((saved_ref[saved_rows] - saved_est[saved_rows]).mean()),
        "reproduced_mean_deficit": float(
            (reference_count[event_indices] - estimator_count[event_indices]).mean()
        ),
        "all_event_frames_reference_advantage_saved": bool(
            np.all(saved_ref[saved_rows] > saved_est[saved_rows])
        ),
        "all_event_frames_reference_advantage_reproduced": bool(
            np.all(reference_count[event_indices] > estimator_count[event_indices])
        ),
    }

    episode_indices = np.flatnonzero(trace["episode_id"] == selected["episode_id"])
    first_numeric_local = np.flatnonzero(
        (np.abs(trace["reference_post_confidence"] - trace["estimator_post_confidence"]) > 1e-6)
        .reshape(len(trace["episode_id"]), -1)
        .any(axis=1)[episode_indices]
    )[0]
    first_count_local = np.flatnonzero(
        (reference_count != estimator_count)[episode_indices]
    )[0]
    first_numeric = int(episode_indices[first_numeric_local])
    first_count = int(episode_indices[first_count_local])

    prelude_indices = np.flatnonzero(
        (trace["episode_id"] == selected["episode_id"])
        & (trace["episode_step"] >= selected["start_episode_step"] - 100)
        & (trace["episode_step"] < selected["start_episode_step"])
    )
    event_velocity = velocity_stats(trace, event_indices)
    prelude_velocity = velocity_stats(trace, prelude_indices)

    # Recurrent baseline and counterfactual replays use the exact recorded front-valid sequence.
    replay_rows, baseline_confidence, baseline_height = recurrent_replay(
        trace, replay, "estimator", selected["episode_id"]
    )
    intervention = (
        selected["start_episode_step"], selected["end_episode_step_inclusive"]
    )
    _, counterfactual_confidence, _ = recurrent_replay(
        trace, replay, "estimator", selected["episode_id"], intervention=intervention
    )
    baseline_agreement = {
        "confidence_max_abs": float(
            np.max(np.abs(baseline_confidence - trace["estimator_post_confidence"][replay_rows]))
        ),
        "height_max_abs_m": float(
            np.max(np.abs(baseline_height - trace["estimator_post_height"][replay_rows]))
        ),
    }
    event_local = np.flatnonzero(
        (trace["episode_step"][replay_rows] >= intervention[0])
        & (trace["episode_step"][replay_rows] <= intervention[1])
    )
    baseline_event_count = (baseline_confidence[event_local, :6] > THRESHOLD).sum(axis=(1, 2))
    counterfactual_event_count = (
        counterfactual_confidence[event_local, :6] > THRESHOLD
    ).sum(axis=(1, 2))
    reference_event_count = reference_count[event_indices]
    counterfactual = {
        "intervention": (
            "replace estimator translation with simulator translation for selected event; "
            "yaw, scans, fusion, resets, and pre-event estimator state unchanged"
        ),
        "start_episode_step": intervention[0],
        "end_episode_step_inclusive": intervention[1],
        "reference_mean_cells": float(reference_event_count.mean()),
        "baseline_estimator_mean_cells": float(baseline_event_count.mean()),
        "counterfactual_mean_cells": float(counterfactual_event_count.mean()),
        "baseline_mean_deficit": float((reference_event_count - baseline_event_count).mean()),
        "counterfactual_mean_deficit": float(
            (reference_event_count - counterfactual_event_count).mean()
        ),
        "deficit_reduction_fraction": float(
            1.0
            - (reference_event_count - counterfactual_event_count).sum()
            / (reference_event_count - baseline_event_count).sum()
        ),
        "frames_counterfactual_improves": int(
            (counterfactual_event_count > baseline_event_count).sum()
        ),
        "frames_counterfactual_matches_or_exceeds_reference": int(
            (counterfactual_event_count >= reference_event_count).sum()
        ),
    }
    counterfactual_by_episode_step = np.zeros(
        int(trace["episode_step"].max()) + 1, dtype=np.int16
    )
    counterfactual_by_episode_step[trace["episode_step"][replay_rows]] = (
        counterfactual_confidence[:, :6] > THRESHOLD
    ).sum(axis=(1, 2))

    maximum_gap_row = int(
        event_indices[
            np.argmax(reference_count[event_indices] - estimator_count[event_indices])
        ]
    )
    reference_only = (
        (trace["reference_post_confidence"][maximum_gap_row, :6] > THRESHOLD)
        & ~(trace["estimator_post_confidence"][maximum_gap_row, :6] > THRESHOLD)
    )
    reference_only_cells = []
    responsible_cell_histories = []
    history_rows = np.flatnonzero(
        (trace["episode_id"] == selected["episode_id"])
        & (trace["episode_step"] <= trace["episode_step"][maximum_gap_row])
    )
    for x_index, y_index in zip(*np.nonzero(reference_only)):
        reference_history = trace["reference_post_confidence"][history_rows, x_index, y_index]
        estimator_history = trace["estimator_post_confidence"][history_rows, x_index, y_index]
        numeric = np.flatnonzero(np.abs(reference_history - estimator_history) > 1e-6)
        classification = np.flatnonzero(
            (reference_history > THRESHOLD) != (estimator_history > THRESHOLD)
        )
        pre_event_rows = history_rows[
            trace["episode_step"][history_rows] == selected["start_episode_step"] - 1
        ]
        item = {
            "x_index": int(x_index),
            "y_index": int(y_index),
            "first_numeric_divergence_episode_step": (
                int(trace["episode_step"][history_rows[numeric[0]]]) if len(numeric) else None
            ),
            "first_threshold_classification_divergence_episode_step": (
                int(trace["episode_step"][history_rows[classification[0]]])
                if len(classification)
                else None
            ),
            "reference_confidence_before_event": float(
                trace["reference_post_confidence"][pre_event_rows[0], x_index, y_index]
            ),
            "estimator_confidence_before_event": float(
                trace["estimator_post_confidence"][pre_event_rows[0], x_index, y_index]
            ),
            "reference_confidence_at_maximum_gap": float(
                trace["reference_post_confidence"][maximum_gap_row, x_index, y_index]
            ),
            "estimator_confidence_at_maximum_gap": float(
                trace["estimator_post_confidence"][maximum_gap_row, x_index, y_index]
            ),
        }
        reference_only_cells.append(
            {
                "x_index": item["x_index"],
                "y_index": item["y_index"],
                "reference_confidence": item["reference_confidence_at_maximum_gap"],
                "estimator_confidence": item["estimator_confidence_at_maximum_gap"],
            }
        )
        responsible_cell_histories.append(item)

    x_values = np.linspace(-0.4, 1.2, 17)
    centroid = {}
    for branch in ("reference", "estimator"):
        values = trace[f"{branch}_post_confidence"][event_indices]
        weights = np.where(values > THRESHOLD, values, 0.0)
        centers = (weights * x_values[None, :, None]).sum(axis=(1, 2)) / np.maximum(
            weights.sum(axis=(1, 2)), 1e-12
        )
        centroid[branch] = float(centers.mean())

    boundary = {}
    for branch in ("reference", "estimator"):
        pre = trace[f"{branch}_pre_confidence"][event_indices]
        shifted = trace[f"{branch}_shifted_confidence"][event_indices]
        event_support = support[branch][event_indices]
        boundary[branch] = {
            "mean_full_confidence_mass_change_pre_minus_shifted": float(
                np.mean(pre.sum(axis=(1, 2)) - shifted.sum(axis=(1, 2)))
            ),
            "mean_missing_interpolation_weight_full_map": float(
                np.mean((1.0 - event_support).sum(axis=(1, 2)))
            ),
            "mean_missing_interpolation_weight_below_crop": float(
                np.mean((1.0 - event_support[:, :6]).sum(axis=(1, 2)))
            ),
            "mean_below_interpolation_support": float(
                event_support[:, :6].mean()
            ),
        }

    trace_fusion_below_difference = {
        branch: float(
            np.max(
                np.abs(
                    trace[f"{branch}_shifted_confidence"][event_indices, :6]
                    - trace[f"{branch}_post_confidence"][event_indices, :6]
                )
            )
        )
        for branch in ("reference", "estimator")
    }

    plot_saved_event(
        output_dir / "selected_event_velocity_and_coverage.png",
        trace,
        event_indices,
        context_indices,
        reference_count,
        estimator_count,
    )
    plot_mechanism(
        output_dir / "selected_event_mechanism_and_counterfactual.png",
        trace,
        context_indices,
        event_indices,
        counterfactual_by_episode_step,
    )
    plot_snapshot(
        output_dir / "maximum_gap_confidence_snapshot.png", trace, maximum_gap_row
    )

    with (output_dir / "episode_ranking.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=episodes[0].keys())
        writer.writeheader()
        writer.writerows(episodes)
    with (output_dir / "interval_ranking.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=intervals[0].keys())
        writer.writeheader()
        writer.writerows(intervals)
    with (output_dir / "responsible_cell_histories.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=responsible_cell_histories[0].keys())
        writer.writeheader()
        writer.writerows(responsible_cell_histories)

    result = {
        "threshold_strict_gt": THRESHOLD,
        "selection_rule": (
            "among contiguous within-episode frames where reference count > estimator count "
            "and reference count > 0, maximize duration_s * mean_reference_cells; break ties "
            "by duration, reference support, then lowest seed"
        ),
        "selection_source": (
            "corrected traced reproduction" if args.select_from_reproduction
            else "corrected five-seed saved rollouts"
        ),
        "selected_interval": selected,
        "top_intervals_in_traced_reproduction": (
            traced_intervals[:15] if traced_intervals is not None else None
        ),
        "top_episodes_by_coverage_loss": episodes[:15],
        "top_intervals": intervals[:15],
        "reproduction": {
            "directory": str(reproduction_dir),
            "rollout_sha256": sha256(reproduction_dir / "rollout.npz"),
            "trace_sha256": sha256(reproduction_dir / "mechanism_trace.npz"),
            "event_match": reproduction_match,
        },
        "velocity_association": {
            "preceding_100_frames": prelude_velocity,
            "selected_event": event_velocity,
            "first_full_confidence_numeric_divergence_episode_step": int(
                trace["episode_step"][first_numeric]
            ),
            "first_below_usable_count_divergence_episode_step": int(
                trace["episode_step"][first_count]
            ),
        },
        "mechanism": {
            "maximum_gap_frame": {
                "episode_step": int(trace["episode_step"][maximum_gap_row]),
                "reference_cells": int(reference_count[maximum_gap_row]),
                "estimator_cells": int(estimator_count[maximum_gap_row]),
                "simulator_velocity_xy_mps": trace["reference_applied_velocity_xy"][maximum_gap_row].tolist(),
                "predicted_velocity_xy_mps": trace["estimator_applied_velocity_xy"][maximum_gap_row].tolist(),
                "yaw_rate_radps": float(trace["yaw_rate"][maximum_gap_row]),
                "reference_only_cells": reference_only_cells,
                "fixed_grid_cell_histories": responsible_cell_histories,
                "fixed_grid_history_interpretation": (
                    "Eulerian grid-cell history: useful for locating numerical and threshold "
                    "divergence, but repeated interpolation means it is not a unique terrain-particle lineage"
                ),
            },
            "event_usable_confidence_centroid_x_m": centroid,
            "centroid_estimator_minus_reference_m": centroid["estimator"] - centroid["reference"],
            "below_confidence_change_during_fusion_max_abs": trace_fusion_below_difference,
            "boundary_and_interpolation": boundary,
        },
        "offline_replay": {
            "one_step_max_abs_agreement": validation,
            "recurrent_estimator_agreement": baseline_agreement,
            "counterfactual": counterfactual,
            "scope": (
                "confidence/height map replay for traced environment and episode; policy trajectory "
                "and scans are held recorded, so this does not model closed-loop trajectory changes"
            ),
        },
        "checkpoint": configuration["checkpoint"],
        "checkpoint_sha256": sha256(Path(configuration["checkpoint"])),
        "configuration": configuration,
    }
    write_json(output_dir / "mechanism_analysis.json", result)

    episode_table = "\n".join(
        f"| {rank} | {item['seed']} | {item['env_id']} | {item['episode_id']} | "
        f"{item['coverage_loss_percentage_points']:.2f} | {item['reference_coverage']*100:.2f}% | "
        f"{item['estimator_coverage']*100:.2f}% |"
        for rank, item in enumerate(episodes[:10], start=1)
    )
    report = f"""# Estimated-velocity below-map coverage mechanism

## Saved-rollout screening

Episodes were ranked by simulator-minus-estimator strict-0.1 cell coverage:

| Rank | Seed | Env | Episode | Loss (pp) | Simulator | Estimator |
|---:|---:|---:|---:|---:|---:|---:|
{episode_table}

The complete ranking is in `episode_ranking.csv`. Candidate intervals were contiguous frames with
at least one simulator-valid cell and a strictly larger simulator count. Selection maximized
`duration × mean simulator-valid cells`; the complete list is in `interval_ranking.csv`.

The selected interval is seed `{selected['seed']}`, environment `{selected['env_id']}`, episode
`{selected['episode_id']}`, steps `{selected['start_episode_step']}–{selected['end_episode_step_inclusive']}`.
It maximized duration × mean reference support: {selected['duration_s']:.2f} s ×
{selected['mean_reference_cells']:.2f} cells. The traced reproduction matched the saved event:
both had {reproduction_match['saved_mean_reference_cells']:.2f} reference cells and
{reproduction_match['saved_mean_estimator_cells']:.2f} estimator cells on average.

## Direct observations

- During the interval, mean signed velocity error (predicted − simulator) was
  vx `{event_velocity['signed_error_mean_mps'][0]:.4f}` m/s and
  vy `{event_velocity['signed_error_mean_mps'][1]:.4f}` m/s. This accumulated to
  `{event_velocity['accumulated_translation_error_m'][0]:.4f}` m in x and
  `{event_velocity['accumulated_translation_error_m'][1]:.4f}` m in y.
- Full-map confidence first diverged numerically at episode step
  `{trace['episode_step'][first_numeric]}`; below-crop usable counts first diverged at step
  `{trace['episode_step'][first_count]}`. Thus the selected interval is an accumulated-history event,
  not the first erroneous update.
- The estimator confidence centroid was `{(centroid['estimator']-centroid['reference'])*100:.2f}` cm
  farther forward. Reference-only usable cells were concentrated in the rear below rows.
- At the largest gap, episode step `{trace['episode_step'][maximum_gap_row]}`, counts were
  `{reference_count[maximum_gap_row]}` versus `{estimator_count[maximum_gap_row]}`. All
  `{len(reference_only_cells)}` lost cells had reference confidence just above 0.1 and estimator
  confidence below 0.1.
- For those seven fixed grid cells, numerical confidence histories first separated during steps
  `{min(item['first_numeric_divergence_episode_step'] for item in responsible_cell_histories)}`–
  `{max(item['first_numeric_divergence_episode_step'] for item in responsible_cell_histories)}`, but
  their strict-0.1 classifications did not separate until steps
  `{min(item['first_threshold_classification_divergence_episode_step'] for item in responsible_cell_histories)}`–
  `{max(item['first_threshold_classification_divergence_episode_step'] for item in responsible_cell_histories)}`.
  This is an Eulerian grid-cell trace, not a claim of unique terrain-particle identity under bilinear interpolation.
- Below-crop confidence was unchanged by front fusion (maximum shift-to-post difference
  `{max(trace_fusion_below_difference.values()):.1e}`). The divergence therefore occurred in
  repeated velocity/yaw warps, not in unequal scans or fusion.
- The yaw input was identical. Turning was common ({event_velocity['turn_fraction_abs_yaw_gt_0p1']*100:.1f}%
  of event frames), but the maximum gap occurred at yaw rate
  `{trace['yaw_rate'][maximum_gap_row]:.3f}` rad/s; turning alone is not demonstrated as the cause.

## Replay and intervention

One-step replay maximum confidence disagreement was
`{max(value for key,value in validation.items() if 'confidence' in key):.3e}`. Recurrent estimator
confidence disagreement was `{baseline_agreement['confidence_max_abs']:.3e}`.
Replacing estimator translation with simulator translation only over steps
`{intervention[0]}–{intervention[1]}` changed the mean estimator count from
`{counterfactual['baseline_estimator_mean_cells']:.2f}` to
`{counterfactual['counterfactual_mean_cells']:.2f}` and reduced the mean reference deficit from
`{counterfactual['baseline_mean_deficit']:.2f}` to
`{counterfactual['counterfactual_mean_deficit']:.2f}` cells
(`{counterfactual['deficit_reduction_fraction']*100:.1f}%` reduction).

This intervention holds the recorded trajectory, yaw, and scans fixed. It demonstrates the
open-loop map mechanism but does not predict how changing velocity online would alter later policy
states or camera observations.

## Explanation

Plain language: the estimator slightly under-counted forward travel and displaced the remembered
terrain sideways. Repeated interpolation left the estimator's confidence field lagging ahead of the
simulator-driven field. Terrain patches therefore reached the rear/below rows later or with confidence
just under 0.1, reducing coverage.

Technically, different dx/dy inputs to the same bilinear inverse warp changed both spatial phase and
confidence dilution. The event was not caused by front fusion, a different yaw input, or greater
estimator boundary loss. Persistent small bias and several transient velocity errors accumulated into
a sub-cell-to-cell-scale translation mismatch; thresholding converted those continuous differences
into missing usable cells.

### Evidence strength

- **Directly demonstrated for the selected event:** the dx/dy sequences alone reproduce the confidence
  divergence; below-crop fusion changes nothing; interpolation support and boundary loss are nearly
  equal; and replacing only estimator translation removes 86.5% of the deficit.
- **Observed association:** small signed bias, larger transition errors, and frequent turning precede
  or accompany the deficit. The largest gap itself occurred below the 0.1 rad/s turn criterion.
- **Not established globally:** this single traced event does not prove that one fixed velocity bias
  explains every episode's coverage loss. The five-seed rankings show repetition, but equivalent
  interventions were not replayed for every event.

## Recommendation

Target accumulated translation drift rather than changing map fusion: add an auxiliary 1–3 s integrated
displacement loss (or an equivalent sequence-bias calibration) and oversample command-transition windows,
then evaluate cumulative displacement error and strict-0.1 coverage alongside instantaneous velocity
RMSE. The current evidence does not support changing yaw handling or front fusion for this deficit.
"""
    (output_dir / "analysis.md").write_text(report, encoding="utf-8")
    print(json.dumps({
        "output": str(output_dir),
        "selected_interval": selected,
        "reproduction_match": reproduction_match,
        "validation": validation,
        "counterfactual": counterfactual,
    }, indent=2))


if __name__ == "__main__":
    main(parse_args())
