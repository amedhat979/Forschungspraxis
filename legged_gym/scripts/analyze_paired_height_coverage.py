#!/usr/bin/env python3
"""Analyze below-robot availability from a saved paired height-memory rollout."""

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CELL_COUNT = 6 * 11


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--translation-threshold", type=float, default=0.1)
    parser.add_argument("--turn-threshold", type=float, default=0.1)
    parser.add_argument("--sustained-forward-seconds", type=float, default=0.5)
    return parser.parse_args()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def frame_fraction(mask):
    return {"frames": int(mask.sum()), "fraction": float(mask.mean())}


def valid_summary(row_mask, counts):
    frames = int(row_mask.sum())
    if frames == 0:
        return {"frames": 0}
    denominator = frames * CELL_COUNT
    return {
        "frames": frames,
        "frame_fraction": float(row_mask.mean()),
        "reference_cell_coverage": float(counts["reference"][row_mask].sum() / denominator),
        "estimator_cell_coverage": float(counts["estimator"][row_mask].sum() / denominator),
        "common_cell_coverage": float(counts["common"][row_mask].sum() / denominator),
        "reference_only_cell_coverage": float(
            counts["reference_only"][row_mask].sum() / denominator
        ),
        "estimator_only_cell_coverage": float(
            counts["estimator_only"][row_mask].sum() / denominator
        ),
        "frames_with_any_reference": int(np.sum(counts["reference"][row_mask] > 0)),
        "frames_with_any_estimator": int(np.sum(counts["estimator"][row_mask] > 0)),
        "frames_with_any_common": int(np.sum(counts["common"][row_mask] > 0)),
        "fraction_frames_with_any_common": float(
            np.mean(counts["common"][row_mask] > 0)
        ),
        "mean_common_cells_per_frame": float(np.mean(counts["common"][row_mask])),
    }


def paired_errors(data, row_mask):
    common = data["common_valid"][row_mask]
    cells = int(common.sum())
    if cells == 0:
        return {
            "common_cells": 0,
            "reference_mae_m": None,
            "reference_rmse_m": None,
            "estimator_mae_m": None,
            "estimator_rmse_m": None,
            "delta_mae_m": None,
            "delta_rmse_m": None,
        }
    reference_error = (
        data["reference_below_height"][row_mask] - data["true_below_height"][row_mask]
    )[common].astype(np.float64)
    estimator_error = (
        data["estimator_below_height"][row_mask] - data["true_below_height"][row_mask]
    )[common].astype(np.float64)
    reference_mae = float(np.mean(np.abs(reference_error)))
    reference_rmse = float(np.sqrt(np.mean(reference_error ** 2)))
    estimator_mae = float(np.mean(np.abs(estimator_error)))
    estimator_rmse = float(np.sqrt(np.mean(estimator_error ** 2)))
    return {
        "common_cells": cells,
        "reference_mae_m": reference_mae,
        "reference_rmse_m": reference_rmse,
        "estimator_mae_m": estimator_mae,
        "estimator_rmse_m": estimator_rmse,
        "delta_mae_m": estimator_mae - reference_mae,
        "delta_rmse_m": estimator_rmse - reference_rmse,
    }


def contiguous_sustained_mask(data, candidate, minimum_frames):
    result = np.zeros(len(candidate), dtype=bool)
    groups = defaultdict(list)
    for row, key in enumerate(zip(data["env_id"], data["episode_id"])):
        groups[(int(key[0]), int(key[1]))].append(row)
    for indices in groups.values():
        indices = np.asarray(indices, dtype=np.int64)
        values = candidate[indices]
        start = 0
        while start < len(indices):
            if not values[start]:
                start += 1
                continue
            end = start + 1
            while end < len(indices) and values[end]:
                end += 1
            if end - start >= minimum_frames:
                result[indices[start:end]] = True
            start = end
    return result


def first_time(indices, count, time_since_reset):
    available = indices[count[indices] > 0]
    if len(available) == 0:
        return None
    return float(time_since_reset[available[0]])


def reference_only_empty_estimator_stretches(groups, counts, data, time_since_reset, dt):
    """Find contiguous within-episode runs with reference support but no estimator support."""
    stretches = []
    longest_by_episode = []
    for (env_id, episode_id), index_list in sorted(groups.items()):
        indices = np.asarray(index_list, dtype=np.int64)
        selected = (counts["reference"][indices] > 0) & (counts["estimator"][indices] == 0)
        episode_stretches = []
        start = 0
        while start < len(indices):
            if not selected[start]:
                start += 1
                continue
            end = start + 1
            while end < len(indices) and selected[end]:
                end += 1
            rows = indices[start:end]
            reference_counts = counts["reference"][rows]
            item = {
                "env_id": env_id,
                "episode_id": episode_id,
                "start_row": int(rows[0]),
                "end_row_inclusive": int(rows[-1]),
                "start_episode_step": int(data["episode_step"][rows[0]]),
                "end_episode_step": int(data["episode_step"][rows[-1]]),
                "start_time_since_reset_s": float(time_since_reset[rows[0]]),
                "end_time_since_reset_s": float(time_since_reset[rows[-1]]),
                "frames": int(len(rows)),
                "duration_s": float(len(rows) * dt),
                "reference_valid_cells_min": int(reference_counts.min()),
                "reference_valid_cells_mean": float(reference_counts.mean()),
                "reference_valid_cells_max": int(reference_counts.max()),
            }
            stretches.append(item)
            episode_stretches.append(item)
            start = end
        longest_by_episode.append(
            {
                "env_id": env_id,
                "episode_id": episode_id,
                "longest": (
                    max(episode_stretches, key=lambda item: item["frames"])
                    if episode_stretches
                    else None
                ),
            }
        )
    stretches.sort(key=lambda item: (item["frames"], item["reference_valid_cells_mean"]), reverse=True)
    return stretches, longest_by_episode


def describe_frame(row, data, counts, time_since_reset, motion_masks):
    common = data["common_valid"][row]
    common_count = int(common.sum())
    result = {
        "row": int(row),
        "env_id": int(data["env_id"][row]),
        "episode_id": int(data["episode_id"][row]),
        "episode_step": int(data["episode_step"][row]),
        "simulation_time_s": float(data["simulation_time_s"][row]),
        "time_since_reset_s": float(time_since_reset[row]),
        "reset_row": bool(data["reset"][row]),
        "camera_fused": bool(data["camera_fused"][row]),
        "reference_valid_cells": int(counts["reference"][row]),
        "estimator_valid_cells": int(counts["estimator"][row]),
        "common_valid_cells": common_count,
        "reference_only_cells": int(counts["reference_only"][row]),
        "estimator_only_cells": int(counts["estimator_only"][row]),
        "simulator_velocity_xy_mps": data["simulator_velocity_xy"][row].tolist(),
        "planar_speed_mps": float(np.linalg.norm(data["simulator_velocity_xy"][row])),
        "yaw_rate_radps": float(data["yaw_rate"][row]),
        "motion_categories": [name for name, mask in motion_masks.items() if mask[row]],
    }
    one_row = np.zeros(len(data["env_id"]), dtype=bool)
    one_row[row] = True
    result["paired_height_error_on_common_cells"] = paired_errors(data, one_row)
    if common_count:
        difference = np.abs(
            data["reference_below_height"][row] - data["estimator_below_height"][row]
        )
        result["max_map_to_map_difference_on_common_cells_m"] = float(
            difference[common].max()
        )
    else:
        result["max_map_to_map_difference_on_common_cells_m"] = None
    return result


def plot_episode_traces(path, representative, data, counts, dt):
    figure, axes = plt.subplots(
        len(representative), 1, figsize=(12, 4.0 * len(representative)), constrained_layout=True
    )
    axes = np.atleast_1d(axes)
    for axis, (key, indices) in zip(axes, representative):
        indices = np.asarray(indices, dtype=np.int64)
        time_axis = (data["episode_step"][indices] + 1) * dt
        axis.step(
            time_axis, counts["common"][indices], where="post", label="common", linewidth=1.5
        )
        axis.step(
            time_axis,
            counts["reference_only"][indices],
            where="post",
            label="reference only",
            alpha=0.85,
        )
        axis.step(
            time_axis,
            counts["estimator_only"][indices],
            where="post",
            label="estimator only",
            alpha=0.85,
        )
        axis.set(
            title=f"env {key[0]} episode {key[1]}",
            xlabel="time since reset (s)",
            ylabel="below cells / 66",
            ylim=(-1, CELL_COUNT + 1),
        )
        axis.grid(True, alpha=0.25)
        axis.legend(ncol=3)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_common_distribution(path, common_count):
    values, frequency = np.unique(common_count, return_counts=True)
    figure, axis = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    axis.bar(values, frequency, width=0.85)
    axis.set(
        xlabel="common valid cells in frame (out of 66)",
        ylabel="frames",
        title="Distribution includes zero-common frames",
    )
    axis.grid(True, axis="y", alpha=0.25)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_snapshot(path, row, title, data):
    reference = data["reference_below_height"][row]
    estimator = data["estimator_below_height"][row]
    truth = data["true_below_height"][row]
    reference_valid = data["reference_below_valid"][row]
    estimator_valid = data["estimator_below_valid"][row]
    common = reference_valid & estimator_valid
    reference_only = reference_valid & ~estimator_valid
    estimator_only = estimator_valid & ~reference_valid
    extent = max(float(np.max(np.abs(np.stack((truth, reference, estimator))))), 0.05)

    figure, axes = plt.subplots(2, 4, figsize=(14, 7), constrained_layout=True)
    for axis, mask, name in zip(
        axes[0],
        (reference_valid, estimator_valid, reference_only, estimator_only),
        ("reference valid", "estimator valid", "reference only", "estimator only"),
    ):
        axis.imshow(mask, vmin=0, vmax=1, cmap="gray", origin="lower")
        axis.set_title(f"{name} ({int(mask.sum())})")

    masked_values = (
        np.where(reference_valid, reference, np.nan),
        np.where(estimator_valid, estimator, np.nan),
        np.where(common, reference - truth, np.nan),
        np.where(common, estimator - truth, np.nan),
    )
    names = (
        "reference height (valid only)",
        "estimator height (valid only)",
        "reference error (common)",
        "estimator error (common)",
    )
    for index, (axis, values, name) in enumerate(zip(axes[1], masked_values, names)):
        limit = extent if index < 2 else max(float(np.nanmax(np.abs(values))) if np.any(np.isfinite(values)) else 0.01, 0.01)
        image = axis.imshow(values, vmin=-limit, vmax=limit, cmap="coolwarm", origin="lower")
        axis.set_title(name)
        figure.colorbar(image, ax=axis, shrink=0.72)
    figure.suptitle(title)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def analyze(args):
    experiment_dir = args.experiment_dir.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Analysis output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    configuration = json.loads((experiment_dir / "configuration.json").read_text())
    base_metrics = json.loads((experiment_dir / "metrics.json").read_text())
    with np.load(experiment_dir / "rollout.npz", allow_pickle=False) as stored:
        data = {name: stored[name] for name in stored.files}
    dt = float(configuration["control_dt_s"])
    rows = len(data["env_id"])

    reference_valid = data["reference_below_valid"]
    estimator_valid = data["estimator_below_valid"]
    common = reference_valid & estimator_valid
    reference_only = reference_valid & ~estimator_valid
    estimator_only = estimator_valid & ~reference_valid
    both_invalid = ~reference_valid & ~estimator_valid
    counts = {
        "reference": reference_valid.sum(axis=(1, 2)).astype(np.int16),
        "estimator": estimator_valid.sum(axis=(1, 2)).astype(np.int16),
        "common": common.sum(axis=(1, 2)).astype(np.int16),
        "reference_only": reference_only.sum(axis=(1, 2)).astype(np.int16),
        "estimator_only": estimator_only.sum(axis=(1, 2)).astype(np.int16),
        "both_invalid": both_invalid.sum(axis=(1, 2)).astype(np.int16),
    }
    reference_empty = counts["reference"] == 0
    estimator_empty = counts["estimator"] == 0
    frame_classes = {
        "both_empty": reference_empty & estimator_empty,
        "reference_only_nonempty": ~reference_empty & estimator_empty,
        "estimator_only_nonempty": reference_empty & ~estimator_empty,
        "both_nonempty_no_overlap": ~reference_empty & ~estimator_empty & (counts["common"] == 0),
        "at_least_one_common": counts["common"] > 0,
    }
    if sum(int(mask.sum()) for mask in frame_classes.values()) != rows:
        raise RuntimeError("Frame availability classes are not exhaustive")

    time_since_reset = (data["episode_step"].astype(np.float64) + 1.0) * dt
    velocity = data["simulator_velocity_xy"]
    speed = np.linalg.norm(velocity, axis=1)
    translation_threshold = float(args.translation_threshold)
    turn_threshold = float(args.turn_threshold)
    # dt is stored as float32-derived metadata (0.01999999955 here); tolerate
    # that representation so 0.5 s means 25, not 26, control intervals.
    minimum_forward_frames = max(
        1, int(math.ceil(args.sustained_forward_seconds / dt - 1e-6))
    )
    forward_candidate = velocity[:, 0] > translation_threshold
    motion_masks = {
        "sustained_forward": contiguous_sustained_mask(
            data, forward_candidate, minimum_forward_frames
        ),
        "backward_or_lateral": (velocity[:, 0] < -translation_threshold)
        | (np.abs(velocity[:, 1]) > translation_threshold),
        "turn": np.abs(data["yaw_rate"]) > turn_threshold,
        "near_stationary": speed <= translation_threshold,
    }

    groups = defaultdict(list)
    for row, key in enumerate(zip(data["env_id"], data["episode_id"])):
        groups[(int(key[0]), int(key[1]))].append(row)
    stretches, longest_by_episode = reference_only_empty_estimator_stretches(
        groups, counts, data, time_since_reset, dt
    )
    episode_results = []
    never = {"reference": [], "estimator": [], "common": []}
    for key, index_list in sorted(groups.items()):
        indices = np.asarray(index_list, dtype=np.int64)
        completed = bool(data["reset"][indices].any())
        termination = (
            "timeout"
            if data["truncated"][indices].any()
            else "contact"
            if data["terminated"][indices].any()
            else "collection_end"
        )
        first = {
            "reference_s": first_time(indices, counts["reference"], time_since_reset),
            "estimator_s": first_time(indices, counts["estimator"], time_since_reset),
            "common_s": first_time(indices, counts["common"], time_since_reset),
        }
        for name in never:
            if first[f"{name}_s"] is None:
                never[name].append({"env_id": key[0], "episode_id": key[1]})
        row_mask = np.zeros(rows, dtype=bool)
        row_mask[indices] = True
        episode_results.append(
            {
                "env_id": key[0],
                "episode_id": key[1],
                "frames": int(len(indices)),
                "recorded_duration_s": float(len(indices) * dt),
                "partial": not completed,
                "termination": termination,
                "initial_bootstrap_step_excluded": bool(
                    key[1] == 0 and configuration.get("bootstrap_step_excluded", False)
                ),
                "first_valid_time_since_reset": first,
                "coverage": valid_summary(row_mask, counts),
                "paired_height_error": paired_errors(data, row_mask),
            }
        )

    time_bins = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, float("inf")]
    time_breakdown = []
    for lower, upper in zip(time_bins[:-1], time_bins[1:]):
        row_mask = (time_since_reset >= lower) & (time_since_reset < upper)
        time_breakdown.append(
            {
                "range_s": [lower, None if math.isinf(upper) else upper],
                "coverage": valid_summary(row_mask, counts),
            }
        )

    threshold_results = []
    for minimum_common in (1, 5, 10):
        row_mask = counts["common"] >= minimum_common
        threshold_results.append(
            {
                "minimum_common_cells_per_frame": minimum_common,
                "retained_frames": int(row_mask.sum()),
                "retained_frame_fraction": float(row_mask.mean()),
                "paired_height_error": paired_errors(data, row_mask),
            }
        )

    gap_row = int(np.argmax(counts["reference_only"] + counts["estimator_only"]))
    raw_difference = np.abs(
        data["reference_below_height"] - data["estimator_below_height"]
    )
    disagreement_flat = int(np.argmax(raw_difference))
    disagreement_row, disagreement_x, disagreement_y = np.unravel_index(
        disagreement_flat, raw_difference.shape
    )
    disagreement_row = int(disagreement_row)
    disagreement_cell_validity = {
        "reference_valid": bool(reference_valid[disagreement_row, disagreement_x, disagreement_y]),
        "estimator_valid": bool(estimator_valid[disagreement_row, disagreement_x, disagreement_y]),
        "common_valid": bool(common[disagreement_row, disagreement_x, disagreement_y]),
    }
    common_difference_max = float(raw_difference[common].max()) if common.any() else None
    if common.any():
        common_flat = int(np.argmax(np.where(common, raw_difference, -np.inf)))
        common_row, common_x, common_y = np.unravel_index(common_flat, raw_difference.shape)
        common_row = int(common_row)
    else:
        common_row, common_x, common_y = disagreement_row, disagreement_x, disagreement_y

    common_frequency = np.bincount(counts["common"], minlength=CELL_COUNT + 1)
    total_cells = rows * CELL_COUNT
    report = {
        "source_experiment": str(experiment_dir),
        "source_checkpoint": configuration["checkpoint"],
        "seed": int(configuration["seed"]),
        "rows": rows,
        "control_dt_s": dt,
        "below_crop_shape": [6, 11],
        "frame_availability": {
            name: frame_fraction(mask) for name, mask in frame_classes.items()
        },
        "cell_availability": {
            "total_cells": total_cells,
            "common_valid": {
                "cells": int(common.sum()), "fraction": float(common.sum() / total_cells)
            },
            "reference_only": {
                "cells": int(reference_only.sum()),
                "fraction": float(reference_only.sum() / total_cells),
            },
            "estimator_only": {
                "cells": int(estimator_only.sum()),
                "fraction": float(estimator_only.sum() / total_cells),
            },
            "both_invalid_shared_missing": {
                "cells": int(both_invalid.sum()),
                "fraction": float(both_invalid.sum() / total_cells),
            },
            "reference_valid_total": {
                "cells": int(reference_valid.sum()),
                "fraction": float(reference_valid.sum() / total_cells),
            },
            "estimator_valid_total": {
                "cells": int(estimator_valid.sum()),
                "fraction": float(estimator_valid.sum() / total_cells),
            },
            "missing_breakdown_conditioned_on_not_common": {
                "not_common_cells": int(total_cells - common.sum()),
                "both_invalid_fraction": float(
                    both_invalid.sum() / (total_cells - common.sum())
                ),
                "reference_only_fraction": float(
                    reference_only.sum() / (total_cells - common.sum())
                ),
                "estimator_only_fraction": float(
                    estimator_only.sum() / (total_cells - common.sum())
                ),
            },
            "branch_specific_valid_cells": {
                "total": int(reference_only.sum() + estimator_only.sum()),
                "reference_only_fraction": float(
                    reference_only.sum() / (reference_only.sum() + estimator_only.sum())
                ),
                "estimator_only_fraction": float(
                    estimator_only.sum() / (reference_only.sum() + estimator_only.sum())
                ),
            },
        },
        "common_cells_per_frame_distribution": {
            "frequency_by_cell_count": {
                str(value): int(frequency)
                for value, frequency in enumerate(common_frequency)
                if frequency > 0
            },
            "mean": float(np.mean(counts["common"])),
            "median": float(np.median(counts["common"])),
            "quantiles": {
                str(quantile): float(np.quantile(counts["common"], quantile))
                for quantile in (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
            },
            "frames_with_any_common_fraction": float(np.mean(counts["common"] > 0)),
            "common_cell_coverage_fraction": float(common.sum() / total_cells),
        },
        "first_coverage_by_episode": episode_results,
        "episodes_never_observed": never,
        "reference_valid_estimator_empty_stretches": {
            "definition": "reference_valid_count > 0 and estimator_valid_count == 0",
            "total_stretches": len(stretches),
            "longest_overall": stretches[:20],
            "longest_by_episode": longest_by_episode,
        },
        "coverage_by_time_since_reset": time_breakdown,
        "motion_definitions": {
            "translation_threshold_mps": translation_threshold,
            "turn_threshold_radps": turn_threshold,
            "sustained_forward": (
                f"vx > {translation_threshold} m/s continuously for at least "
                f"{args.sustained_forward_seconds} s ({minimum_forward_frames} frames)"
            ),
            "backward_or_lateral": (
                f"vx < -{translation_threshold} m/s OR |vy| > {translation_threshold} m/s"
            ),
            "turn": f"|yaw rate| > {turn_threshold} rad/s",
            "near_stationary": f"sqrt(vx^2 + vy^2) <= {translation_threshold} m/s",
            "categories_overlap": True,
            "overlap_note": (
                "Turn is independent of translation; sustained forward may overlap lateral; "
                "near-stationary may overlap turn because it uses planar speed only."
            ),
        },
        "coverage_by_motion": {
            name: valid_summary(mask, counts) for name, mask in motion_masks.items()
        },
        "paired_error_by_common_cell_threshold": threshold_results,
        "representative_frames": {
            "large_coverage_gap": {
                "selection": "maximum reference-only plus estimator-only cells in one frame",
                **describe_frame(gap_row, data, counts, time_since_reset, motion_masks),
            },
            "largest_raw_below_height_disagreement": {
                "selection": "maximum absolute reference-estimator below-height value before masking",
                **describe_frame(
                    disagreement_row, data, counts, time_since_reset, motion_masks
                ),
                "cell_index": [int(disagreement_x), int(disagreement_y)],
                "raw_difference_m": float(
                    raw_difference[disagreement_row, disagreement_x, disagreement_y]
                ),
                "cell_validity": disagreement_cell_validity,
                "maximum_difference_on_any_common_valid_cell_m": common_difference_max,
            },
            "largest_common_valid_height_disagreement": {
                "selection": "maximum absolute reference-estimator difference on a common-valid cell",
                **describe_frame(common_row, data, counts, time_since_reset, motion_masks),
                "cell_index": [int(common_x), int(common_y)],
                "map_to_map_difference_m": float(
                    raw_difference[common_row, common_x, common_y]
                ),
            },
        },
        "saved_diagnostic_limits": {
            "directly_available": [
                "both 6x11 height maps and validity masks",
                "estimator below confidence",
                "terrain truth",
                "simulator/predicted velocity, yaw rate, commands, camera-fusion flag",
                "episode/reset/termination timing",
            ],
            "not_recorded": [
                "full 17x11 reference and estimator validity masks/heights per frame",
                "reference confidence per below cell",
                "front-grid validity and confidence supplied to each fusion",
                "fractional translation residual and interpolation support per branch",
                "per-cell age/source provenance",
            ],
            "consequence": (
                "The saved rollout measures when and where coverage diverges, but cannot prove "
                "whether a particular divergence originated in interpolation support, confidence "
                "decay, fractional residuals, or an earlier front-grid fusion event."
            ),
        },
        "base_run_metrics": base_metrics["map_metrics_on_common_valid_cells"],
    }

    per_frame_path = output_dir / "coverage_per_frame.npz"
    np.savez_compressed(
        per_frame_path,
        env_id=data["env_id"],
        episode_id=data["episode_id"],
        episode_step=data["episode_step"],
        time_since_reset_s=time_since_reset,
        simulation_time_s=data["simulation_time_s"],
        reference_valid_count=counts["reference"],
        estimator_valid_count=counts["estimator"],
        common_valid_count=counts["common"],
        reference_only_count=counts["reference_only"],
        estimator_only_count=counts["estimator_only"],
        both_invalid_count=counts["both_invalid"],
        **{f"frame_class_{name}": mask for name, mask in frame_classes.items()},
        **{f"motion_{name}": mask for name, mask in motion_masks.items()},
    )
    write_json(output_dir / "coverage_analysis.json", report)

    ranked_groups = sorted(
        groups.items(),
        key=lambda item: int(
            (counts["reference_only"][item[1]] + counts["estimator_only"][item[1]]).sum()
        ),
        reverse=True,
    )
    plot_episode_traces(
        output_dir / "coverage_episode_traces.png", ranked_groups[:2], data, counts, dt
    )
    plot_common_distribution(
        output_dir / "common_valid_cells_distribution.png", counts["common"]
    )
    plot_snapshot(
        output_dir / "large_coverage_gap.png",
        gap_row,
        f"Large coverage gap, row {gap_row}",
        data,
    )
    plot_snapshot(
        output_dir / "largest_raw_height_disagreement.png",
        disagreement_row,
        f"Largest raw below-height disagreement, row {disagreement_row}",
        data,
    )
    plot_snapshot(
        output_dir / "largest_common_valid_height_disagreement.png",
        common_row,
        f"Largest common-valid height disagreement, row {common_row}",
        data,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"Coverage analysis: {output_dir}")
    return report


if __name__ == "__main__":
    analyze(parse_args())
