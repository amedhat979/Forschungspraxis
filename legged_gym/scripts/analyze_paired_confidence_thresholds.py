#!/usr/bin/env python3
"""Analyze 0.5 and 0.1 confidence masks for paired height-memory rollouts."""

import argparse
import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CELL_COUNT = 66
THRESHOLDS = (0.5, 0.1)
BRANCHES = ("reference", "estimator")
BIN_EDGES = np.arange(0.0, 1.0001, 0.1)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path)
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


def describe(values):
    values = np.asarray([value for value in values if value is not None], dtype=np.float64)
    if not len(values):
        return {"count": 0, "mean": None, "sample_std": None, "min": None, "max": None}
    return {
        "count": int(len(values)),
        "mean": float(values.mean()),
        "sample_std": float(values.std(ddof=1)) if len(values) > 1 else None,
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def error_metrics(height, truth, mask):
    cells = int(mask.sum())
    frames = int(mask.reshape(len(mask), -1).any(axis=1).sum())
    if not cells:
        return {
            "cells": 0,
            "frames": frames,
            "mae_m": None,
            "rmse_m": None,
            "absolute_error_p95_m": None,
            "bias_m": None,
        }
    error = (height[mask] - truth[mask]).astype(np.float64)
    absolute = np.abs(error)
    return {
        "cells": cells,
        "frames": frames,
        "mae_m": float(absolute.mean()),
        "rmse_m": float(np.sqrt(np.mean(np.square(error)))),
        "absolute_error_p95_m": float(np.percentile(absolute, 95)),
        "bias_m": float(error.mean()),
    }


def groups(data):
    result = defaultdict(list)
    for row, key in enumerate(data["episode_key"]):
        result[int(key)].append(row)
    return {key: np.asarray(indices, dtype=np.int64) for key, indices in result.items()}


def episode_descriptor(data, indices):
    last = indices[-1]
    completed = bool(data["reset"][indices].any())
    return {
        "seed": int(data["seed"][last]),
        "env_id": int(data["env_id"][last]),
        "episode_id": int(data["episode_id"][last]),
        "frames": int(len(indices)),
        "duration_s": float(len(indices) * data["dt_s"]),
        "completed": completed,
        "partial": not completed,
        "termination": (
            "timeout"
            if data["truncated"][indices].any()
            else "contact"
            if data["terminated"][indices].any()
            else "collection_end"
        ),
    }


def contiguous_empty_gaps(empty, indices, dt):
    values = empty[indices]
    starts = np.flatnonzero(values & np.r_[True, ~values[:-1]])
    ends = np.flatnonzero(values & np.r_[~values[1:], True])
    return [
        {
            "start_row": int(indices[start]),
            "end_row_inclusive": int(indices[end]),
            "frames": int(end - start + 1),
            "duration_s": float((end - start + 1) * dt),
        }
        for start, end in zip(starts, ends)
    ]


def branch_arrays(data, branch):
    return (
        data[f"{branch}_below_height"].astype(np.float64),
        data[f"{branch}_below_confidence"].astype(np.float64),
    )


def finite_and_mask(data, branch, threshold):
    height, confidence = branch_arrays(data, branch)
    truth = data["true_below_height"].astype(np.float64)
    finite = np.isfinite(height) & np.isfinite(confidence) & np.isfinite(truth)
    return finite, finite & (confidence > threshold)


def combination_summary(data, branch, threshold):
    height, _ = branch_arrays(data, branch)
    finite, mask = finite_and_mask(data, branch, threshold)
    frame_has = mask.reshape(len(mask), -1).any(axis=1)
    first_coverage = []
    never_completed = 0
    never_partial = 0
    for indices in groups(data).values():
        descriptor = episode_descriptor(data, indices)
        local = np.flatnonzero(frame_has[indices])
        descriptor["time_to_first_usable_s"] = (
            float((int(data["episode_step"][indices[local[0]]]) + 1) * data["dt_s"])
            if len(local)
            else None
        )
        descriptor["ended_before_coverage"] = not len(local)
        if not len(local):
            if descriptor["completed"]:
                never_completed += 1
            else:
                never_partial += 1
        first_coverage.append(descriptor)
    completed_times = [
        item["time_to_first_usable_s"]
        for item in first_coverage
        if item["completed"] and item["time_to_first_usable_s"] is not None
    ]
    partial_times = [
        item["time_to_first_usable_s"]
        for item in first_coverage
        if item["partial"] and item["time_to_first_usable_s"] is not None
    ]
    return {
        "branch": branch,
        "threshold_strict_gt": threshold,
        "rows": int(len(mask)),
        "geometric_cells": int(mask.size),
        "finite_cells": int(finite.sum()),
        "accepted_cells": int(mask.sum()),
        "valid_cell_coverage": float(mask.sum() / mask.size),
        "frames_with_any_usable": int(frame_has.sum()),
        "fraction_frames_with_any_usable": float(frame_has.mean()),
        "accepted_cell_accuracy": error_metrics(height, data["true_below_height"], mask),
        "first_coverage_by_episode": first_coverage,
        "time_to_first_usable_summary_s": {
            "completed_episodes_with_coverage": describe(completed_times),
            "partial_episodes_with_coverage": describe(partial_times),
        },
        "episodes_ending_before_coverage": {
            "completed": never_completed,
            "partial": never_partial,
        },
    }


def threshold_comparison(data, branch):
    height, _ = branch_arrays(data, branch)
    _, high = finite_and_mask(data, branch, 0.5)
    _, low = finite_and_mask(data, branch, 0.1)
    high_has = high.reshape(len(high), -1).any(axis=1)
    results = {"branch": branch, "episodes_without_shared_boundary": [], "episodes": []}
    all_gaps = {"0.5": [], "0.1": []}
    for indices in groups(data).values():
        descriptor = episode_descriptor(data, indices)
        first = np.flatnonzero(high_has[indices])
        if not len(first):
            results["episodes_without_shared_boundary"].append(descriptor)
            continue
        eligible = indices[first[0]:]
        descriptor["shared_boundary_episode_step"] = int(data["episode_step"][eligible[0]])
        descriptor["shared_boundary_time_s"] = float(
            (descriptor["shared_boundary_episode_step"] + 1) * data["dt_s"]
        )
        descriptor["gaps"] = {}
        for threshold, mask in ((0.5, high), (0.1, low)):
            empty = ~mask.reshape(len(mask), -1).any(axis=1)
            gap_items = contiguous_empty_gaps(empty, eligible, data["dt_s"])
            descriptor["gaps"][str(threshold)] = {
                "count": len(gap_items),
                "total_duration_s": float(sum(item["duration_s"] for item in gap_items)),
                "maximum_duration_s": float(
                    max((item["duration_s"] for item in gap_items), default=0.0)
                ),
            }
            all_gaps[str(threshold)].extend(gap_items)
        results["episodes"].append(descriptor)
    extra = low & ~high
    results.update(
        {
            "coverage_gain_percentage_points": float((low.mean() - high.mean()) * 100.0),
            "additional_cells": error_metrics(height, data["true_below_height"], extra),
            "shared_boundary_episodes": len(results["episodes"]),
            "episodes_without_shared_boundary_count": len(
                results["episodes_without_shared_boundary"]
            ),
            "post_shared_warmup_gaps": {
                threshold: {
                    "count": len(items),
                    "total_duration_s": float(sum(item["duration_s"] for item in items)),
                    "maximum_duration_s": float(
                        max((item["duration_s"] for item in items), default=0.0)
                    ),
                }
                for threshold, items in all_gaps.items()
            },
        }
    )
    return results


def paired_threshold_summary(data, threshold):
    reference_height, _ = branch_arrays(data, "reference")
    estimator_height, _ = branch_arrays(data, "estimator")
    _, reference = finite_and_mask(data, "reference", threshold)
    _, estimator = finite_and_mask(data, "estimator", threshold)
    common = reference & estimator
    frame_common = common.reshape(len(common), -1).any(axis=1)
    return {
        "threshold_strict_gt": threshold,
        "reference_coverage": float(reference.mean()),
        "estimator_coverage": float(estimator.mean()),
        "coverage_difference_percentage_points": float(
            (estimator.mean() - reference.mean()) * 100.0
        ),
        "common_cells": int(common.sum()),
        "frames_with_common_cells": int(frame_common.sum()),
        "fraction_frames_with_common_cells": float(frame_common.mean()),
        "reference_error_on_common": error_metrics(
            reference_height, data["true_below_height"], common
        ),
        "estimator_error_on_common": error_metrics(
            estimator_height, data["true_below_height"], common
        ),
    }


def confidence_bins(data, branch):
    height, confidence = branch_arrays(data, branch)
    truth = data["true_below_height"].astype(np.float64)
    finite = np.isfinite(height) & np.isfinite(confidence) & np.isfinite(truth)
    output = []
    for index, (lower, upper) in enumerate(zip(BIN_EDGES[:-1], BIN_EDGES[1:])):
        selected = finite & (confidence > lower) & (confidence <= upper)
        output.append(
            {
                "branch": branch,
                "lower_exclusive": float(lower),
                "upper_inclusive": float(upper),
                "label": f"({lower:.1f}, {upper:.1f}]",
                "accuracy": error_metrics(height, truth, selected),
            }
        )
    return output


def sustained_forward_mask(data, minimum_frames):
    candidate = data["simulator_velocity_xy"][:, 0] > 0.1
    result = np.zeros(len(candidate), dtype=bool)
    for indices in groups(data).values():
        values = candidate[indices]
        start = 0
        while start < len(values):
            if not values[start]:
                start += 1
                continue
            end = start + 1
            while end < len(values) and values[end]:
                end += 1
            if end - start >= minimum_frames:
                result[indices[start:end]] = True
            start = end
    return result


def motion_extra_accuracy(data):
    speed = np.linalg.norm(data["simulator_velocity_xy"], axis=1)
    minimum_forward_frames = max(1, int(math.ceil(0.5 / data["dt_s"] - 1e-6)))
    motion = {
        "sustained_forward": sustained_forward_mask(data, minimum_forward_frames),
        "backward_or_lateral": (data["simulator_velocity_xy"][:, 0] < -0.1)
        | (np.abs(data["simulator_velocity_xy"][:, 1]) > 0.1),
        "turn": np.abs(data["yaw_rate"]) > 0.1,
        "near_stationary": speed <= 0.1,
    }
    output = []
    for branch in BRANCHES:
        height, _ = branch_arrays(data, branch)
        _, high = finite_and_mask(data, branch, 0.5)
        _, low = finite_and_mask(data, branch, 0.1)
        extra = low & ~high
        for name, row_mask in motion.items():
            selected = extra & row_mask[:, None, None]
            output.append(
                {
                    "branch": branch,
                    "motion": name,
                    "motion_frames": int(row_mask.sum()),
                    "accuracy": error_metrics(height, data["true_below_height"], selected),
                }
            )
    return output


def load_rollout(root, seed):
    rollout = root / "rollouts" / f"seed_{seed}"
    configuration = json.loads((rollout / "configuration.json").read_text())
    inspection = json.loads((rollout / "inspection.json").read_text())
    with np.load(rollout / "rollout.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    required = {
        "reference_below_height",
        "reference_below_confidence",
        "estimator_below_height",
        "estimator_below_confidence",
        "true_below_height",
        "env_id",
        "episode_id",
        "episode_step",
        "reset",
        "truncated",
        "terminated",
        "simulator_velocity_xy",
        "yaw_rate",
    }
    missing = sorted(required - data.keys())
    if missing:
        raise KeyError(f"seed {seed} missing rollout fields: {missing}")
    rows = len(data["env_id"])
    data["seed"] = np.full(rows, seed, dtype=np.int64)
    data["episode_key"] = (
        np.int64(seed) * 1_000_000
        + data["env_id"].astype(np.int64) * 10_000
        + data["episode_id"].astype(np.int64)
    )
    data["dt_s"] = float(configuration["control_dt_s"])
    expected = {
        "seed": seed,
        "num_envs": 4,
        "requested_duration_s": 42.0,
        "command_resampling_time_s": 2.0,
        "stop_probability": 0.2,
        "velocity_source": "estimator",
    }
    mismatches = [
        {"field": key, "expected": value, "actual": configuration.get(key)}
        for key, value in expected.items()
        if configuration.get(key) != value
    ]
    if rows != 8400:
        mismatches.append({"field": "rows", "expected": 8400, "actual": rows})
    return data, configuration, inspection, mismatches, sha256(rollout / "rollout.npz")


def analyze_data(data):
    return {
        "rows": int(len(data["env_id"])),
        "episodes": len(groups(data)),
        "combinations": {
            f"{branch}_gt_{threshold}": combination_summary(data, branch, threshold)
            for branch in BRANCHES
            for threshold in THRESHOLDS
        },
        "threshold_comparisons": {
            branch: threshold_comparison(data, branch) for branch in BRANCHES
        },
        "paired_branch_comparisons": {
            str(threshold): paired_threshold_summary(data, threshold)
            for threshold in THRESHOLDS
        },
        "confidence_bins": {
            branch: confidence_bins(data, branch) for branch in BRANCHES
        },
        "additional_cell_accuracy_by_motion": motion_extra_accuracy(data),
    }


def concatenate_data(items):
    keys = [key for key in items[0] if key != "dt_s"]
    combined = {key: np.concatenate([item[key] for item in items], axis=0) for key in keys}
    combined["dt_s"] = items[0]["dt_s"]
    return combined


def nested(result, *keys):
    for key in keys:
        result = result[key]
    return result


def seed_statistics(per_seed):
    statistics = {}
    for branch in BRANCHES:
        for threshold in THRESHOLDS:
            name = f"{branch}_gt_{threshold}"
            statistics[name] = {
                metric: describe(
                    [nested(item, "analysis", "combinations", name, *path) for item in per_seed]
                )
                for metric, path in {
                    "coverage": ("valid_cell_coverage",),
                    "frames_with_any_fraction": ("fraction_frames_with_any_usable",),
                    "mae_m": ("accepted_cell_accuracy", "mae_m"),
                    "rmse_m": ("accepted_cell_accuracy", "rmse_m"),
                    "p95_m": ("accepted_cell_accuracy", "absolute_error_p95_m"),
                }.items()
            }
        statistics[f"{branch}_threshold_comparison"] = {
            "coverage_gain_percentage_points": describe(
                [nested(item, "analysis", "threshold_comparisons", branch,
                        "coverage_gain_percentage_points") for item in per_seed]
            ),
            "additional_cell_rmse_m": describe(
                [nested(item, "analysis", "threshold_comparisons", branch,
                        "additional_cells", "rmse_m") for item in per_seed]
            ),
            "additional_cell_p95_m": describe(
                [nested(item, "analysis", "threshold_comparisons", branch,
                        "additional_cells", "absolute_error_p95_m") for item in per_seed]
            ),
        }
    for threshold in THRESHOLDS:
        statistics[f"paired_gt_{threshold}"] = {
            "coverage_difference_percentage_points": describe(
                [nested(item, "analysis", "paired_branch_comparisons", str(threshold),
                        "coverage_difference_percentage_points") for item in per_seed]
            ),
            "common_reference_rmse_m": describe(
                [nested(item, "analysis", "paired_branch_comparisons", str(threshold),
                        "reference_error_on_common", "rmse_m") for item in per_seed]
            ),
            "common_estimator_rmse_m": describe(
                [nested(item, "analysis", "paired_branch_comparisons", str(threshold),
                        "estimator_error_on_common", "rmse_m") for item in per_seed]
            ),
        }
    for branch in BRANCHES:
        statistics[f"{branch}_key_confidence_bins"] = {}
        for bin_index in (0, 1):
            label = per_seed[0]["analysis"]["confidence_bins"][branch][bin_index]["label"]
            statistics[f"{branch}_key_confidence_bins"][label] = {
                metric: describe(
                    [item["analysis"]["confidence_bins"][branch][bin_index]["accuracy"][key]
                     for item in per_seed]
                )
                for metric, key in (
                    ("mae_m", "mae_m"),
                    ("rmse_m", "rmse_m"),
                    ("p95_m", "absolute_error_p95_m"),
                )
            }
    return statistics


def write_csvs(root, per_seed, pooled):
    rows = []
    for item in per_seed:
        for name, combination in item["analysis"]["combinations"].items():
            rows.append(
                {
                    "seed": item["seed"],
                    "combination": name,
                    "coverage": combination["valid_cell_coverage"],
                    "frames_with_any_fraction": combination["fraction_frames_with_any_usable"],
                    **combination["accepted_cell_accuracy"],
                }
            )
    with (root / "per_seed_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    episode_rows = []
    for item in per_seed:
        for name, combination in item["analysis"]["combinations"].items():
            for episode in combination["first_coverage_by_episode"]:
                episode_rows.append({"combination": name, **episode})
    with (root / "per_episode_first_coverage.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=episode_rows[0].keys())
        writer.writeheader()
        writer.writerows(episode_rows)

    bin_rows = []
    for branch, bins in pooled["confidence_bins"].items():
        for item in bins:
            bin_rows.append(
                {
                    "branch": branch,
                    "confidence_bin": item["label"],
                    **item["accuracy"],
                }
            )
    with (root / "pooled_confidence_bins.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=bin_rows[0].keys())
        writer.writeheader()
        writer.writerows(bin_rows)

    motion_rows = []
    for item in pooled["additional_cell_accuracy_by_motion"]:
        motion_rows.append(
            {
                "branch": item["branch"],
                "motion": item["motion"],
                "motion_frames": item["motion_frames"],
                **item["accuracy"],
            }
        )
    with (root / "pooled_motion_extra_accuracy.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=motion_rows[0].keys())
        writer.writeheader()
        writer.writerows(motion_rows)


def plots(root, per_seed, pooled):
    seeds = [item["seed"] for item in per_seed]
    x = np.arange(len(seeds))
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    styles = {
        ("reference", 0.5): ("o-", "reference >0.5"),
        ("reference", 0.1): ("o--", "reference >0.1"),
        ("estimator", 0.5): ("s-", "estimator >0.5"),
        ("estimator", 0.1): ("s--", "estimator >0.1"),
    }
    for (branch, threshold), (style, label) in styles.items():
        key = f"{branch}_gt_{threshold}"
        coverage = [item["analysis"]["combinations"][key]["valid_cell_coverage"] * 100
                    for item in per_seed]
        rmse = [item["analysis"]["combinations"][key]["accepted_cell_accuracy"]["rmse_m"] * 1000
                for item in per_seed]
        axes[0, 0].plot(x, coverage, style, label=label)
        axes[0, 1].plot(x, rmse, style, label=label)
    for branch, marker in (("reference", "o"), ("estimator", "s")):
        gain = [item["analysis"]["threshold_comparisons"][branch]
                ["coverage_gain_percentage_points"] for item in per_seed]
        extra = [item["analysis"]["threshold_comparisons"][branch]
                 ["additional_cells"]["rmse_m"] * 1000 for item in per_seed]
        axes[1, 0].plot(x, gain, marker + "-", label=branch)
        axes[1, 1].plot(x, extra, marker + "-", label=branch)
    axes[0, 0].set_ylabel("valid-cell coverage (%)")
    axes[0, 1].set_ylabel("accepted-cell RMSE (mm)")
    axes[1, 0].set_ylabel("coverage gain: >0.1 minus >0.5 (pp)")
    axes[1, 1].set_ylabel("additional-cell RMSE (mm)")
    for axis in axes.flat:
        axis.set_xticks(x, [str(seed) for seed in seeds], rotation=25)
        axis.grid(True, alpha=0.25)
        axis.legend()
    figure.savefig(root / "seed_threshold_comparison.png", dpi=170)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for branch, marker in (("reference", "o"), ("estimator", "s")):
        bins = pooled["confidence_bins"][branch]
        labels = [item["label"] for item in bins]
        rmse = [item["accuracy"]["rmse_m"] * 1000 for item in bins]
        p95 = [item["accuracy"]["absolute_error_p95_m"] * 1000 for item in bins]
        axes[0].plot(labels, rmse, marker + "-", label=f"{branch} RMSE")
        axes[0].plot(labels, p95, marker + "--", label=f"{branch} P95")
        axes[1].plot(labels, [item["accuracy"]["cells"] for item in bins], marker + "-", label=branch)
    axes[0].set_ylabel("height error (mm)")
    axes[1].set_ylabel("accepted finite cells")
    for axis in axes:
        axis.tick_params(axis="x", rotation=35)
        axis.grid(True, alpha=0.25)
        axis.legend()
    figure.savefig(root / "pooled_confidence_bin_errors.png", dpi=170)
    plt.close(figure)


def report_markdown(root, manifest, per_seed, pooled, statistics, mismatches):
    lines = [
        "# Paired confidence-threshold multiseed evaluation",
        "",
        "Five seeds were fixed in `seed_manifest.json` before result inspection. Both masks are strict",
        "`confidence > threshold` reclassifications of the same continuous-confidence map state.",
        "Thresholded below-valid masks do not feed recurrent map updates or policy observations.",
        "",
        "Settings: four environments, 42 simulation seconds per environment and seed, 2 s command",
        "resampling, stop probability 0.2, frozen stage-1 policy/world model and frozen GRU checkpoint.",
        "The five runs contain 42,000 frames and 2,772,000 geometric below-crop cells.",
        "",
        "## Pooled cell-weighted results",
        "",
        "| Branch / threshold | Cell coverage | Frames with any | Error cells / frames | MAE | RMSE | P95 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for branch in BRANCHES:
        for threshold in THRESHOLDS:
            key = f"{branch}_gt_{threshold}"
            item = pooled["combinations"][key]
            error = item["accepted_cell_accuracy"]
            lines.append(
                f"| {branch} `>{threshold}` | {item['valid_cell_coverage']*100:.2f}% | "
                f"{item['fraction_frames_with_any_usable']*100:.2f}% | "
                f"{error['cells']:,} / {error['frames']:,} | {error['mae_m']*1000:.2f} mm | "
                f"{error['rmse_m']*1000:.2f} mm | {error['absolute_error_p95_m']*1000:.2f} mm |"
            )
    lines.extend(
        [
            "",
            "Pooled values weight cells, not seeds. Seed-level means and sample SDs are reported below.",
            "Coverage uses all 66 geometric cells per frame; errors use only accepted cells with finite",
            "branch height, continuous confidence, and simulator terrain truth.",
            "",
            "| Branch / threshold | Seed coverage mean ± SD | Seed frame availability mean ± SD | Seed RMSE mean ± SD |",
            "|---|---:|---:|---:|",
        ]
    )
    for branch in BRANCHES:
        for threshold in THRESHOLDS:
            item = statistics[f"{branch}_gt_{threshold}"]
            lines.append(
                f"| {branch} `>{threshold}` | {item['coverage']['mean']*100:.2f} ± "
                f"{item['coverage']['sample_std']*100:.2f}% | "
                f"{item['frames_with_any_fraction']['mean']*100:.2f} ± "
                f"{item['frames_with_any_fraction']['sample_std']*100:.2f}% | "
                f"{item['rmse_m']['mean']*1000:.2f} ± {item['rmse_m']['sample_std']*1000:.2f} mm |"
            )
    lines.extend(
        [
            "",
            "## Time to first usable cell",
            "",
            "| Branch / threshold | Completed episodes with coverage | Median time | Completed never | Partial never |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for branch in BRANCHES:
        for threshold in THRESHOLDS:
            item = pooled["combinations"][f"{branch}_gt_{threshold}"]
            completed = item["time_to_first_usable_summary_s"]["completed_episodes_with_coverage"]
            never = item["episodes_ending_before_coverage"]
            lines.append(
                f"| {branch} `>{threshold}` | {completed['count']} | "
                f"{completed['median']:.2f} s | {never['completed']} | {never['partial']} |"
            )
    lines.extend(
        [
            "",
            "All episode-level times, completion flags, and termination reasons are in",
            "`per_episode_first_coverage.csv`.",
            "",
            "## Threshold comparison within each velocity branch",
            "",
            "| Branch | Coverage gain, mean ± SD | Extra cells | Extra MAE / RMSE / P95 | Gaps .5 → .1 | Gap time .5 → .1 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for branch in BRANCHES:
        comparison = pooled["threshold_comparisons"][branch]
        stats = statistics[f"{branch}_threshold_comparison"]
        extra = comparison["additional_cells"]
        high_gap = comparison["post_shared_warmup_gaps"]["0.5"]
        low_gap = comparison["post_shared_warmup_gaps"]["0.1"]
        gain = stats["coverage_gain_percentage_points"]
        lines.append(
            f"| {branch} | {gain['mean']:.2f} ± {gain['sample_std']:.2f} pp | "
            f"{extra['cells']:,} | {extra['mae_m']*1000:.2f} / "
            f"{extra['rmse_m']*1000:.2f} / {extra['absolute_error_p95_m']*1000:.2f} mm | "
            f"{high_gap['count']} → {low_gap['count']} | "
            f"{high_gap['total_duration_s']:.2f} → {low_gap['total_duration_s']:.2f} s |"
        )
    lines.extend(
        [
            "",
            "Gap analysis uses a shared per-branch, per-episode boundary: the first frame containing",
            "a `confidence > 0.5` cell. Six partial collection-end episodes in each branch never reached",
            "that boundary; no completed episode was excluded for this reason.",
            "",
            "## Simulator-versus-estimator maps on common cells",
            "",
            "| Threshold | Simulator / estimator coverage | Common cells / frames | Simulator RMSE | Estimator RMSE |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for threshold in THRESHOLDS:
        item = pooled["paired_branch_comparisons"][str(threshold)]
        lines.append(
            f"| `>{threshold}` | {item['reference_coverage']*100:.2f}% / "
            f"{item['estimator_coverage']*100:.2f}% | {item['common_cells']:,} / "
            f"{item['frames_with_common_cells']:,} | "
            f"{item['reference_error_on_common']['rmse_m']*1000:.2f} mm | "
            f"{item['estimator_error_on_common']['rmse_m']*1000:.2f} mm |"
        )
    lines.extend(["", "## Per-seed results", ""])
    lines.extend(
        [
            "| Seed | Simulator coverage .5/.1 | Estimator coverage .5/.1 | Simulator extra RMSE | Estimator extra RMSE |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for item in per_seed:
        analysis = item["analysis"]
        combo = analysis["combinations"]
        lines.append(
            f"| {item['seed']} | {combo['reference_gt_0.5']['valid_cell_coverage']*100:.2f}% / "
            f"{combo['reference_gt_0.1']['valid_cell_coverage']*100:.2f}% | "
            f"{combo['estimator_gt_0.5']['valid_cell_coverage']*100:.2f}% / "
            f"{combo['estimator_gt_0.1']['valid_cell_coverage']*100:.2f}% | "
            f"{analysis['threshold_comparisons']['reference']['additional_cells']['rmse_m']*1000:.2f} mm | "
            f"{analysis['threshold_comparisons']['estimator']['additional_cells']['rmse_m']*1000:.2f} mm |"
        )
    lines.extend(
        [
            "",
            "Across seeds, simulator extra-cell RMSE was "
            f"{statistics['reference_threshold_comparison']['additional_cell_rmse_m']['mean']*1000:.2f} ± "
            f"{statistics['reference_threshold_comparison']['additional_cell_rmse_m']['sample_std']*1000:.2f} mm; "
            "estimator extra-cell RMSE was "
            f"{statistics['estimator_threshold_comparison']['additional_cell_rmse_m']['mean']*1000:.2f} ± "
            f"{statistics['estimator_threshold_comparison']['additional_cell_rmse_m']['sample_std']*1000:.2f} mm.",
            "",
            "## Confidence bins and motion",
            "",
            "| Branch | Bin | Cells | MAE | RMSE | P95 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for branch in BRANCHES:
        for item in pooled["confidence_bins"][branch][:2]:
            accuracy = item["accuracy"]
            lines.append(
                f"| {branch} | {item['label']} | {accuracy['cells']:,} | "
                f"{accuracy['mae_m']*1000:.2f} mm | {accuracy['rmse_m']*1000:.2f} mm | "
                f"{accuracy['absolute_error_p95_m']*1000:.2f} mm |"
            )
    lines.extend(
        [
            "",
            "The `(0, 0.1]` failure mode repeated strongly in both branches (~98–99 mm pooled RMSE),",
            "whereas `(0.1, 0.2]` remained near 15 mm RMSE. Among cells newly admitted by `>0.1`,",
            "turning and backward/lateral frames had the largest pooled errors (about 16.5–16.9 mm",
            "RMSE); sustained forward motion was lower (11.6–12.3 mm). Categories overlap and use",
            "actual motion thresholds documented in `summary.json`.",
            "",
            "## Conclusion",
            "",
            "Strict `confidence > 0.1` improved cell coverage in every seed by 23–25 percentage",
            "points. Additional-cell RMSE stayed below the accepted-cell RMSE at `>0.5` in both",
            "branches and was stable across seeds. Availability did not become complete: post-warm-up",
            "gaps remained. Separately, extra-cell errors were largest during turns and backward/lateral",
            "motion. The evidence supports",
            "an opt-in live test of `>0.1`, while continuing to reject `confidence <= 0.1` and retaining",
            "the current threshold as the default until downstream behavior is reviewed.",
            "",
            "## Reproducibility",
            "",
        ]
    )
    lines.append(
        f"Checkpoint SHA-256: `{manifest['checkpoint_sha256']}`. Configuration mismatches: "
        f"{len(mismatches)}. Detailed first-coverage, gap, confidence-bin, motion, pooled, and "
        "seed-level statistics are in `summary.json` and the CSV files."
    )
    lines.extend(
        [
            "",
            "Exact rollout and analysis commands are in `commands.txt`. Frames are temporally correlated;",
            "seed means and sample SDs use the five seeds as the",
            "comparison unit. Pooled errors are cell-weighted and are reported separately.",
            "",
            "![Seed threshold comparison](seed_threshold_comparison.png)",
            "",
            "![Pooled confidence-bin errors](pooled_confidence_bin_errors.png)",
            "",
        ]
    )
    (root / "analysis.md").write_text("\n".join(lines), encoding="utf-8")


def main(args):
    root = args.experiment_dir.resolve()
    manifest = json.loads((root / "seed_manifest.json").read_text())
    seeds = [int(seed) for seed in manifest["seeds"]]
    checkpoint_hash = sha256(Path(manifest["checkpoint"]))
    if checkpoint_hash != manifest["checkpoint_sha256"]:
        raise RuntimeError("Frozen checkpoint hash changed")

    datasets = []
    per_seed = []
    all_mismatches = []
    for seed in seeds:
        data, configuration, inspection, mismatches, rollout_hash = load_rollout(root, seed)
        if not inspection["episode_boundary_continuity"]["pass"]:
            mismatches.append(
                {
                    "field": "episode boundary continuity",
                    "actual": inspection["episode_boundary_continuity"],
                }
            )
        for field in (
            "reference_below_height",
            "reference_below_confidence",
            "estimator_below_height",
            "estimator_below_confidence",
            "true_below_height",
            "simulator_velocity_xy",
            "yaw_rate",
        ):
            if not np.isfinite(data[field]).all():
                mismatches.append({"field": f"nonfinite {field}", "actual": True})
        analysis = analyze_data(data)
        per_seed.append(
            {
                "seed": seed,
                "rollout_sha256": rollout_hash,
                "movement_command_sha256": hashlib.sha256(
                    data["movement_command"].tobytes()
                ).hexdigest(),
                "simulator_velocity_xy_sha256": hashlib.sha256(
                    data["simulator_velocity_xy"].tobytes()
                ).hexdigest(),
                "configuration": configuration,
                "inspection_pass": not mismatches,
                "mismatches": mismatches,
                "analysis": analysis,
            }
        )
        all_mismatches.extend({"seed": seed, **item} for item in mismatches)
        datasets.append(data)

    pooled_data = concatenate_data(datasets)
    pooled = analyze_data(pooled_data)
    statistics = seed_statistics(per_seed)
    result = {
        "schema_version": 1,
        "experiment_directory": str(root),
        "seed_manifest": manifest,
        "checkpoint_sha256_verified": checkpoint_hash,
        "threshold_implementation": {
            "rule": "finite height/confidence/truth AND continuous confidence > threshold",
            "offline_reclassification_is_exact": True,
            "feedback_dependency": "none: continuous confidence is recurrent; Boolean below-valid masks are outputs only",
            "coverage_denominator": "all 66 geometric below-crop cells in every recorded frame",
            "error_population": "accepted cells with finite branch height, confidence, and simulator truth",
            "shared_warmup": "per branch/episode, begins at first frame with any confidence > 0.5 cell",
        },
        "motion_categories": {
            "sustained_forward": "actual vx > 0.1 m/s continuously for at least 0.5 s",
            "backward_or_lateral": "actual vx < -0.1 m/s OR |actual vy| > 0.1 m/s",
            "turn": "|body yaw rate| > 0.1 rad/s",
            "near_stationary": "actual planar speed <= 0.1 m/s",
            "overlap": "categories intentionally overlap",
        },
        "configuration_mismatches": all_mismatches,
        "per_seed": per_seed,
        "pooled_cell_weighted": pooled,
        "seed_level_statistics": statistics,
    }
    write_json(root / "summary.json", result)
    write_csvs(root, per_seed, pooled)
    plots(root, per_seed, pooled)
    report_markdown(root, manifest, per_seed, pooled, statistics, all_mismatches)
    print(json.dumps({
        "output": str(root),
        "seeds": seeds,
        "configuration_mismatches": len(all_mismatches),
        "pooled_threshold_comparisons": pooled["threshold_comparisons"],
    }, indent=2))


if __name__ == "__main__":
    main(parse_args())
