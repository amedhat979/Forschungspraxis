#!/usr/bin/env python3
"""Compare original and corrected paired-map studies around episode resets."""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


THRESHOLDS = (0.5, 0.1)
BRANCHES = ("reference", "estimator")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--corrected", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def load_study(path):
    manifest = json.loads((path / "seed_manifest.json").read_text())
    pieces = defaultdict(list)
    for seed in manifest["seeds"]:
        with np.load(path / "rollouts" / f"seed_{seed}" / "rollout.npz", allow_pickle=False) as archive:
            rows = len(archive["env_id"])
            for name in archive.files:
                pieces[name].append(archive[name])
            pieces["seed"].append(np.full(rows, seed, np.int64))
    return manifest, {name: np.concatenate(value) for name, value in pieces.items()}


def error_metrics(height, truth, mask):
    error = (height - truth)[mask].astype(np.float64)
    if not len(error):
        return {"cells": 0, "mae_m": None, "rmse_m": None, "p95_m": None}
    return {
        "cells": int(len(error)),
        "mae_m": float(np.mean(np.abs(error))),
        "rmse_m": float(np.sqrt(np.mean(error ** 2))),
        "p95_m": float(np.percentile(np.abs(error), 95)),
    }


def velocity_metrics(data, row_mask):
    error = data["predicted_velocity_xy"][row_mask] - data["simulator_velocity_xy"][row_mask]
    return {
        "rows": int(len(error)),
        "vx_mae_mps": float(np.mean(np.abs(error[:, 0]))),
        "vx_rmse_mps": float(np.sqrt(np.mean(error[:, 0] ** 2))),
        "vx_bias_mps": float(np.mean(error[:, 0])),
        "vy_mae_mps": float(np.mean(np.abs(error[:, 1]))),
        "vy_rmse_mps": float(np.sqrt(np.mean(error[:, 1] ** 2))),
        "vy_bias_mps": float(np.mean(error[:, 1])),
    }


def episode_groups(data):
    groups = defaultdict(list)
    for row, key in enumerate(zip(data["seed"], data["env_id"], data["episode_id"])):
        groups[tuple(int(x) for x in key)].append(row)
    return {key: np.asarray(value, np.int64) for key, value in groups.items()}


def gap_metrics(frame_has, high_frame_has, data, groups):
    gaps = []
    no_boundary = 0
    dt = float(np.median(np.diff(np.unique(data["simulation_time_s"]))))
    for indices in groups.values():
        boundary = np.flatnonzero(high_frame_has[indices])
        if not len(boundary):
            no_boundary += 1
            continue
        empty = ~frame_has[indices[boundary[0] :]]
        start = 0
        while start < len(empty):
            if not empty[start]:
                start += 1
                continue
            end = start + 1
            while end < len(empty) and empty[end]:
                end += 1
            gaps.append((end - start) * dt)
            start = end
    return {
        "count": len(gaps),
        "total_duration_s": float(sum(gaps)),
        "maximum_duration_s": float(max(gaps, default=0.0)),
        "episodes_without_shared_gt_0p5_boundary": no_boundary,
    }


def summarize(data):
    truth = data["true_below_height"].astype(np.float64)
    groups = episode_groups(data)
    masks = {}
    combinations = {}
    first_coverage = []
    for branch in BRANCHES:
        height = data[f"{branch}_below_height"].astype(np.float64)
        confidence = data[f"{branch}_below_confidence"].astype(np.float64)
        finite = np.isfinite(height) & np.isfinite(confidence) & np.isfinite(truth)
        for threshold in THRESHOLDS:
            key = f"{branch}_gt_{threshold}"
            mask = finite & (confidence > threshold)
            masks[(branch, threshold)] = mask
            frame_has = mask.reshape(len(mask), -1).any(1)
            combinations[key] = {
                "coverage": float(mask.mean()),
                "accepted_cells": int(mask.sum()),
                "frames_with_any": int(frame_has.sum()),
                "fraction_frames_with_any": float(frame_has.mean()),
                "accuracy": error_metrics(height, truth, mask),
            }
            for episode_key, indices in groups.items():
                local = np.flatnonzero(frame_has[indices])
                completed = bool(data["reset"][indices].any())
                first_coverage.append({
                    "branch": branch, "threshold": threshold,
                    "seed": episode_key[0], "env_id": episode_key[1],
                    "episode_id": episode_key[2], "completed": completed,
                    "partial": not completed,
                    "time_to_first_s": (
                        float((data["episode_step"][indices[local[0]]] + 1) * 0.02)
                        if len(local) else None
                    ),
                })

    paired = {}
    for threshold in THRESHOLDS:
        reference = masks[("reference", threshold)]
        estimator = masks[("estimator", threshold)]
        common = reference & estimator
        paired[str(threshold)] = {
            "reference_coverage": float(reference.mean()),
            "estimator_coverage": float(estimator.mean()),
            "coverage_difference_percentage_points": float((estimator.mean() - reference.mean()) * 100),
            "common_cells": int(common.sum()),
            "reference_common_accuracy": error_metrics(data["reference_below_height"], truth, common),
            "estimator_common_accuracy": error_metrics(data["estimator_below_height"], truth, common),
        }

    thresholds = {}
    for branch in BRANCHES:
        high = masks[(branch, 0.5)]
        low = masks[(branch, 0.1)]
        high_has = high.reshape(len(high), -1).any(1)
        low_has = low.reshape(len(low), -1).any(1)
        extra = low & ~high
        thresholds[branch] = {
            "coverage_gain_percentage_points": float((low.mean() - high.mean()) * 100),
            "additional_cell_accuracy": error_metrics(data[f"{branch}_below_height"], truth, extra),
            "empty_gaps_gt_0p5": gap_metrics(high_has, high_has, data, groups),
            "empty_gaps_gt_0p1": gap_metrics(low_has, high_has, data, groups),
        }

    phase = {
        "first_episode": data["episode_id"] == 0,
        "post_reset_episodes": data["episode_id"] > 0,
    }
    phase_metrics = {}
    for phase_name, rows in phase.items():
        phase_metrics[phase_name] = {"velocity": velocity_metrics(data, rows), "coverage": {}}
        for branch in BRANCHES:
            for threshold in THRESHOLDS:
                mask = masks[(branch, threshold)][rows]
                phase_metrics[phase_name]["coverage"][f"{branch}_gt_{threshold}"] = float(mask.mean())

    first_summary = {}
    for branch in BRANCHES:
        for threshold in THRESHOLDS:
            selected = [x for x in first_coverage if x["branch"] == branch and x["threshold"] == threshold]
            first_summary[f"{branch}_gt_{threshold}"] = {}
            for phase_name, predicate in (
                ("first_episode", lambda x: x["episode_id"] == 0),
                ("post_reset_episodes", lambda x: x["episode_id"] > 0),
            ):
                subset = [x for x in selected if predicate(x)]
                times = [x["time_to_first_s"] for x in subset if x["time_to_first_s"] is not None]
                first_summary[f"{branch}_gt_{threshold}"][phase_name] = {
                    "episodes": len(subset), "with_coverage": len(times),
                    "never_completed": sum(x["time_to_first_s"] is None and x["completed"] for x in subset),
                    "never_partial": sum(x["time_to_first_s"] is None and x["partial"] for x in subset),
                    "median_time_to_first_s": float(np.median(times)) if times else None,
                }

    per_seed = []
    for seed in np.unique(data["seed"]):
        rows = data["seed"] == seed
        per_seed.append({
            "seed": int(seed),
            "vx_rmse_mps": velocity_metrics(data, rows)["vx_rmse_mps"],
            "vy_rmse_mps": velocity_metrics(data, rows)["vy_rmse_mps"],
            **{
                f"{branch}_coverage_gt_{threshold}": float(masks[(branch, threshold)][rows].mean())
                for branch in BRANCHES for threshold in THRESHOLDS
            },
        })
    return {
        "rows": int(len(data["env_id"])), "episodes": len(groups),
        "velocity": velocity_metrics(data, np.ones(len(data["env_id"]), bool)),
        "combinations": combinations, "paired": paired,
        "threshold_comparisons": thresholds, "phase_metrics": phase_metrics,
        "first_coverage": first_summary, "per_seed": per_seed,
    }


def main():
    args = parse_args()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    _, original_data = load_study(args.original.resolve())
    _, corrected_data = load_study(args.corrected.resolve())
    original = summarize(original_data)
    corrected = summarize(corrected_data)
    result = {
        "original_experiment": str(args.original.resolve()),
        "corrected_experiment": str(args.corrected.resolve()),
        "original": original, "corrected": corrected,
        "correction_delta": {
            "estimator_coverage_deficit_gt_0p1_change_percentage_points": (
                corrected["paired"]["0.1"]["coverage_difference_percentage_points"]
                - original["paired"]["0.1"]["coverage_difference_percentage_points"]
            ),
            "estimator_low_threshold_coverage_gain_change_percentage_points": (
                corrected["threshold_comparisons"]["estimator"]["coverage_gain_percentage_points"]
                - original["threshold_comparisons"]["estimator"]["coverage_gain_percentage_points"]
            ),
        },
    }
    write_json(output / "corrected_vs_original_metrics.json", result)
    fields = list(corrected["per_seed"][0])
    with (output / "corrected_per_seed.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(corrected["per_seed"])

    figure, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    labels = ["original", "corrected"]
    studies = [original, corrected]
    x = np.arange(2); width = 0.2
    for index, (branch, threshold) in enumerate((
        ("reference", .5), ("estimator", .5), ("reference", .1), ("estimator", .1)
    )):
        values = [study["combinations"][f"{branch}_gt_{threshold}"]["coverage"] * 100 for study in studies]
        axes[0, 0].bar(x + (index - 1.5) * width, values, width, label=f"{branch} >{threshold}")
    axes[0, 0].set(xticks=x, xticklabels=labels, ylabel="cell coverage (%)", title="Pooled coverage")
    axes[0, 0].legend(fontsize=8); axes[0, 0].grid(axis="y", alpha=.2)
    for threshold in (0.5, 0.1):
        axes[0, 1].plot(labels, [study["paired"][str(threshold)]["coverage_difference_percentage_points"] for study in studies], marker="o", label=f">{threshold}")
    axes[0, 1].axhline(0, color="black", linewidth=.8)
    axes[0, 1].set(title="Estimator minus simulator coverage", ylabel="percentage points")
    axes[0, 1].legend(); axes[0, 1].grid(alpha=.2)
    phase_names = ["first_episode", "post_reset_episodes"]
    for study_name, study in zip(labels, studies):
        axes[1, 0].plot(phase_names, [study["phase_metrics"][p]["velocity"]["vx_rmse_mps"] for p in phase_names], marker="o", label=study_name + " vx")
        axes[1, 0].plot(phase_names, [study["phase_metrics"][p]["velocity"]["vy_rmse_mps"] for p in phase_names], marker="o", linestyle="--", label=study_name + " vy")
    axes[1, 0].set(title="Velocity RMSE by episode phase", ylabel="m/s")
    axes[1, 0].legend(fontsize=8); axes[1, 0].grid(alpha=.2)
    for study_name, study in zip(labels, studies):
        axes[1, 1].plot(phase_names, [study["phase_metrics"][p]["coverage"]["estimator_gt_0.1"] * 100 for p in phase_names], marker="o", label=study_name)
    axes[1, 1].set(title="Estimator >0.1 coverage by phase", ylabel="cell coverage (%)")
    axes[1, 1].legend(); axes[1, 1].grid(alpha=.2)
    figure.savefig(output / "reset_correction_comparison.png", dpi=170)
    plt.close(figure)
    print(json.dumps(result["correction_delta"], indent=2))


if __name__ == "__main__":
    main()
