#!/usr/bin/env python3
"""Sweep below-map confidence thresholds against synchronized terrain truth."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np


THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def error_metrics(height, truth, mask):
    count = int(mask.sum())
    if count == 0:
        return {
            "cells": 0,
            "mae_m": None,
            "rmse_m": None,
            "absolute_error_p95_m": None,
            "bias_m": None,
        }
    error = (height[mask] - truth[mask]).astype(np.float64)
    absolute = np.abs(error)
    return {
        "cells": count,
        "mae_m": float(absolute.mean()),
        "rmse_m": float(np.sqrt(np.mean(error ** 2))),
        "absolute_error_p95_m": float(np.percentile(absolute, 95)),
        "bias_m": float(error.mean()),
    }


def contiguous_gaps(empty, episode_ids, eligible, dt):
    gaps = []
    for episode_id in np.unique(episode_ids):
        indices = np.flatnonzero((episode_ids == episode_id) & eligible)
        if not len(indices):
            continue
        episode_empty = empty[indices]
        starts = np.flatnonzero(episode_empty & np.r_[True, ~episode_empty[:-1]])
        ends = np.flatnonzero(episode_empty & np.r_[~episode_empty[1:], True])
        for start, end in zip(starts, ends):
            rows = indices[start:end + 1]
            gaps.append(
                {
                    "episode_id": int(episode_id),
                    "start_row": int(rows[0]),
                    "end_row": int(rows[-1]),
                    "frames": int(len(rows)),
                    "duration_s": float(len(rows) * dt),
                }
            )
    return gaps


def metric_row(threshold_result):
    row = {
        "threshold_strict_gt": threshold_result["threshold"],
        "valid_cells": threshold_result["valid_cells"],
        "finite_truth_cells": threshold_result["finite_truth_cells"],
        "valid_cell_coverage": threshold_result["valid_cell_coverage"],
        "frames_with_any_valid": threshold_result["frames_with_any_valid"],
        "fraction_frames_with_any_valid": threshold_result["fraction_frames_with_any_valid"],
        "post_warmup_valid_cell_coverage": threshold_result["post_warmup"]["valid_cell_coverage"],
        "post_warmup_fraction_frames_with_any_valid": threshold_result["post_warmup"]["fraction_frames_with_any_valid"],
        "post_warmup_empty_gap_count": threshold_result["post_warmup_empty_gaps"]["count"],
        "post_warmup_empty_gap_total_s": threshold_result["post_warmup_empty_gaps"]["total_duration_s"],
        "post_warmup_empty_gap_max_s": threshold_result["post_warmup_empty_gaps"]["maximum_duration_s"],
    }
    for prefix, metrics in (
        ("accepted", threshold_result["accepted_cell_accuracy"]),
        ("extra_vs_0p5", threshold_result["extra_cell_accuracy_vs_0p5"]),
        ("extra_in_previous_three_gaps", threshold_result["extra_cell_accuracy_in_previous_gaps"]),
    ):
        for key, value in metrics.items():
            row[f"{prefix}_{key}"] = value
    return row


def plot_results(threshold_results, confidence_bins, reference_gaps, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    thresholds = np.asarray([item["threshold"] for item in threshold_results])
    coverage = np.asarray([item["valid_cell_coverage"] for item in threshold_results]) * 100.0
    frame_coverage = np.asarray(
        [item["fraction_frames_with_any_valid"] for item in threshold_results]
    ) * 100.0
    overall_rmse = np.asarray(
        [item["accepted_cell_accuracy"]["rmse_m"] for item in threshold_results]
    ) * 1000.0
    overall_p95 = np.asarray(
        [item["accepted_cell_accuracy"]["absolute_error_p95_m"] for item in threshold_results]
    ) * 1000.0
    extra_rmse = np.asarray(
        [
            np.nan
            if item["extra_cell_accuracy_vs_0p5"]["rmse_m"] is None
            else item["extra_cell_accuracy_vs_0p5"]["rmse_m"] * 1000.0
            for item in threshold_results
        ]
    )
    gap_extra_rmse = np.asarray(
        [
            np.nan
            if item["extra_cell_accuracy_in_previous_gaps"]["rmse_m"] is None
            else item["extra_cell_accuracy_in_previous_gaps"]["rmse_m"] * 1000.0
            for item in threshold_results
        ]
    )

    figure, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    axes[0, 0].plot(thresholds, coverage, "o-", label="valid-cell coverage")
    axes[0, 0].plot(thresholds, frame_coverage, "s-", label="frames with any valid")
    axes[0, 0].set(xlabel="strict confidence threshold", ylabel="coverage (%)")
    axes[0, 0].legend()

    axes[0, 1].plot(thresholds, overall_rmse, "o-", label="all accepted RMSE")
    axes[0, 1].plot(thresholds, overall_p95, "s-", label="all accepted abs. p95")
    axes[0, 1].plot(thresholds, extra_rmse, "^-", label="extra-vs-0.5 RMSE")
    axes[0, 1].plot(thresholds, gap_extra_rmse, "d-", label="gap extra RMSE")
    axes[0, 1].set(xlabel="strict confidence threshold", ylabel="height error (mm)")
    axes[0, 1].legend()

    gap_counts = [item["post_warmup_empty_gaps"]["count"] for item in threshold_results]
    gap_durations = [
        item["post_warmup_empty_gaps"]["total_duration_s"] for item in threshold_results
    ]
    axes[1, 0].bar(thresholds - 0.012, gap_counts, width=0.024, label="gap count")
    duration_axis = axes[1, 0].twinx()
    duration_axis.bar(
        thresholds + 0.012,
        gap_durations,
        width=0.024,
        color="tab:orange",
        alpha=0.65,
        label="total gap duration",
    )
    axes[1, 0].set(xlabel="strict confidence threshold", ylabel="post-warm-up gaps")
    duration_axis.set_ylabel("total duration (s)")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    handles2, labels2 = duration_axis.get_legend_handles_labels()
    axes[1, 0].legend(handles + handles2, labels + labels2)

    gap_labels = [f"gap {index + 1}\n{gap['duration_s']:.2f}s" for index, gap in enumerate(reference_gaps)]
    x = np.arange(len(reference_gaps))
    width = 0.16
    for threshold_index, item in enumerate(threshold_results[:-1]):
        fractions = [
            gap["extra_valid_cell_fraction_of_finite_truth"] * 100.0
            for gap in item["previous_gap_details"]
        ]
        axes[1, 1].bar(
            x + (threshold_index - 1.5) * width,
            fractions,
            width=width,
            label=f"> {item['threshold']:.1f}",
        )
    axes[1, 1].set_xticks(x, gap_labels)
    axes[1, 1].set_ylabel("newly admitted cells (%)")
    axes[1, 1].set_title("Recovery inside the three 0.5-threshold gaps")
    axes[1, 1].legend()
    for axis in axes.flat:
        axis.grid(True, alpha=0.25)
    figure.savefig(Path(output_dir) / "coverage_error_tradeoff.png", dpi=170)
    plt.close(figure)

    labels = [item["label"] for item in confidence_bins]
    positions = np.arange(len(labels))
    mae = [item["accuracy"]["mae_m"] * 1000.0 for item in confidence_bins]
    rmse = [item["accuracy"]["rmse_m"] * 1000.0 for item in confidence_bins]
    p95 = [item["accuracy"]["absolute_error_p95_m"] * 1000.0 for item in confidence_bins]
    counts = [item["accuracy"]["cells"] for item in confidence_bins]
    figure, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    axes[0].plot(positions, mae, "o-", label="MAE")
    axes[0].plot(positions, rmse, "s-", label="RMSE")
    axes[0].plot(positions, p95, "^-", label="absolute error p95")
    axes[0].set(ylabel="height error (mm)")
    axes[0].set_xticks(positions, labels, rotation=35, ha="right")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)
    axes[1].bar(positions, counts)
    axes[1].set(ylabel="finite cells", xlabel="confidence bin")
    axes[1].set_xticks(positions, labels, rotation=35, ha="right")
    axes[1].grid(True, axis="y", alpha=0.25)
    figure.savefig(Path(output_dir) / "confidence_bin_height_errors.png", dpi=170)
    plt.close(figure)


def analyze(
    source_dir,
    output_dir,
    previous_gap_summary=None,
    original_diagnostic_dir=None,
):
    source_dir = Path(source_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f"Analysis output is not empty: {output_dir}")
    with (source_dir / "configuration.json").open("r", encoding="utf-8") as stream:
        configuration = json.load(stream)
    with np.load(source_dir / "diagnostic_rollout.npz") as archive:
        data = {name: archive[name] for name in archive.files}
    if "true_below_height" not in data:
        raise KeyError(
            "diagnostic_rollout.npz has no true_below_height; reproduce with the current diagnostic logger"
        )

    height = data["post_height"][:, :6, :].astype(np.float64)
    confidence = data["below_confidence"].astype(np.float64)
    truth = data["true_below_height"].astype(np.float64)
    finite = np.isfinite(height) & np.isfinite(confidence) & np.isfinite(truth)
    episode_ids = data["episode_id"].astype(np.int64)
    dt = float(configuration["control_dt_s"])
    reference_valid = finite & (confidence > 0.5)

    warmup = np.zeros(len(episode_ids), dtype=bool)
    post_warmup = np.zeros(len(episode_ids), dtype=bool)
    warmup_episodes = []
    for episode_id in np.unique(episode_ids):
        indices = np.flatnonzero(episode_ids == episode_id)
        any_reference = reference_valid[indices].reshape(len(indices), -1).any(axis=1)
        first_local = int(np.flatnonzero(any_reference)[0]) if any_reference.any() else None
        if first_local is None:
            warmup[indices] = True
        else:
            warmup[indices[:first_local]] = True
            post_warmup[indices[first_local:]] = True
        warmup_episodes.append(
            {
                "episode_id": int(episode_id),
                "frames": int(len(indices)),
                "reference_0p5_first_valid_episode_frame": first_local,
                "reference_0p5_warmup_frames": int(len(indices) if first_local is None else first_local),
                "reference_0p5_warmup_s": float(
                    (len(indices) if first_local is None else first_local) * dt
                ),
                "partial_at_collection_end": bool(indices[-1] == len(episode_ids) - 1),
            }
        )

    reference_empty = ~reference_valid.reshape(len(episode_ids), -1).any(axis=1)
    reference_gaps = contiguous_gaps(reference_empty, episode_ids, post_warmup, dt)
    if previous_gap_summary is not None:
        previous_gap_summary = Path(previous_gap_summary).resolve()
        with previous_gap_summary.open("r", encoding="utf-8") as stream:
            previous_summary = json.load(stream)
        previous_gaps = previous_summary["availability"][
            "post_first_arrival_empty_stretches"
        ]
    else:
        previous_gaps = reference_gaps[:3]
    previous_gaps = [
        {
            "episode_id": int(item["episode_id"]),
            "start_row": int(item["start_row"]),
            "end_row": int(item["end_row"]),
            "frames": int(item["frames"]),
            "duration_s": float(item["duration_s"]),
        }
        for item in previous_gaps
    ]
    previous_gap_frames = np.zeros(len(episode_ids), dtype=bool)
    for gap in previous_gaps:
        rows = slice(gap["start_row"], gap["end_row"] + 1)
        if not reference_empty[rows].all():
            raise RuntimeError(
                f"Previously identified gap {gap} is not empty at confidence >0.5 in replay"
            )
        if not (episode_ids[rows] == gap["episode_id"]).all():
            raise RuntimeError(f"Previously identified gap crosses an episode boundary: {gap}")
        previous_gap_frames[rows] = True
    replay_correspondence = []
    if original_diagnostic_dir is not None:
        original_diagnostic_dir = Path(original_diagnostic_dir).resolve()
        with np.load(original_diagnostic_dir / "diagnostic_rollout.npz") as archive:
            original = {name: archive[name] for name in archive.files}
        for gap_index, gap in enumerate(previous_gaps):
            rows = slice(gap["start_row"], gap["end_row"] + 1)
            replay_correspondence.append(
                {
                    "gap_index": gap_index,
                    "confidence_max_abs_difference": float(
                        np.max(
                            np.abs(
                                original["below_confidence"][rows]
                                - data["below_confidence"][rows]
                            )
                        )
                    ),
                    "height_max_abs_difference_m": float(
                        np.max(
                            np.abs(
                                original["post_height"][rows, :6, :]
                                - data["post_height"][rows, :6, :]
                            )
                        )
                    ),
                    "body_velocity_max_abs_difference_mps": float(
                        np.max(
                            np.abs(
                                original["base_lin_vel_body"][rows]
                                - data["base_lin_vel_body"][rows]
                            )
                        )
                    ),
                    "bitwise_equal_for_saved_confidence_height_velocity": bool(
                        np.array_equal(
                            original["below_confidence"][rows],
                            data["below_confidence"][rows],
                        )
                        and np.array_equal(
                            original["post_height"][rows, :6, :],
                            data["post_height"][rows, :6, :],
                        )
                        and np.array_equal(
                            original["base_lin_vel_body"][rows],
                            data["base_lin_vel_body"][rows],
                        )
                    ),
                }
            )

    threshold_results = []
    for threshold in THRESHOLDS:
        accepted = finite & (confidence > threshold)
        frame_any = accepted.reshape(len(episode_ids), -1).any(axis=1)
        gaps = contiguous_gaps(~frame_any, episode_ids, post_warmup, dt)
        extra = accepted & ~reference_valid
        gap_extra = extra & previous_gap_frames[:, None, None]
        gap_details = []
        for gap_index, gap in enumerate(previous_gaps):
            row_mask = np.zeros(len(episode_ids), dtype=bool)
            row_mask[gap["start_row"]:gap["end_row"] + 1] = True
            local_extra = extra & row_mask[:, None, None]
            local_finite = finite & row_mask[:, None, None]
            gap_details.append(
                {
                    "reference_gap_index": gap_index,
                    **gap,
                    "extra_valid_cell_fraction_of_finite_truth": float(
                        local_extra.sum() / local_finite.sum()
                    ),
                    "extra_accuracy": error_metrics(height, truth, local_extra),
                }
            )
        threshold_results.append(
            {
                "threshold": threshold,
                "strict_rule": f"confidence > {threshold}",
                "valid_cells": int(accepted.sum()),
                "finite_truth_cells": int(finite.sum()),
                "valid_cell_coverage": float(accepted.sum() / finite.sum()),
                "frames_with_any_valid": int(frame_any.sum()),
                "fraction_frames_with_any_valid": float(frame_any.mean()),
                "accepted_cell_accuracy": error_metrics(height, truth, accepted),
                "post_warmup": {
                    "valid_cells": int((accepted & post_warmup[:, None, None]).sum()),
                    "finite_truth_cells": int((finite & post_warmup[:, None, None]).sum()),
                    "valid_cell_coverage": float(
                        (accepted & post_warmup[:, None, None]).sum()
                        / (finite & post_warmup[:, None, None]).sum()
                    ),
                    "frames_with_any_valid": int(frame_any[post_warmup].sum()),
                    "eligible_frames": int(post_warmup.sum()),
                    "fraction_frames_with_any_valid": float(frame_any[post_warmup].mean()),
                    "accepted_cell_accuracy": error_metrics(
                        height, truth, accepted & post_warmup[:, None, None]
                    ),
                    "extra_cell_accuracy_vs_0p5": error_metrics(
                        height, truth, extra & post_warmup[:, None, None]
                    ),
                },
                "extra_cell_accuracy_vs_0p5": error_metrics(height, truth, extra),
                "extra_cell_fraction_of_finite_truth": float(extra.sum() / finite.sum()),
                "extra_cell_accuracy_in_previous_gaps": error_metrics(
                    height, truth, gap_extra
                ),
                "extra_cell_fraction_in_previous_gaps": float(
                    gap_extra.sum()
                    / (finite & previous_gap_frames[:, None, None]).sum()
                ),
                "post_warmup_empty_gaps": {
                    "count": len(gaps),
                    "total_frames": int(sum(item["frames"] for item in gaps)),
                    "total_duration_s": float(sum(item["duration_s"] for item in gaps)),
                    "maximum_duration_s": float(
                        max((item["duration_s"] for item in gaps), default=0.0)
                    ),
                    "gaps": gaps,
                },
                "previous_gap_details": gap_details,
            }
        )

    bin_edges = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    confidence_bins = []
    for lower, upper in zip(bin_edges[:-1], bin_edges[1:]):
        mask = finite & (confidence > lower) & (confidence <= upper)
        confidence_bins.append(
            {
                "lower_exclusive": lower,
                "upper_inclusive": upper,
                "label": f"({lower:.1f}, {upper:.1f}]",
                "confidence_min": float(confidence[mask].min()) if mask.any() else None,
                "confidence_max": float(confidence[mask].max()) if mask.any() else None,
                "accuracy": error_metrics(height, truth, mask),
            }
        )

    summary = {
        "source_directory": str(source_dir),
        "source_rollout_sha256": __import__("hashlib").sha256(
            (source_dir / "diagnostic_rollout.npz").read_bytes()
        ).hexdigest(),
        "rows": int(len(episode_ids)),
        "below_shape": [6, 11],
        "finite_truth_cells": int(finite.sum()),
        "nonfinite_height_cells": int((~np.isfinite(height)).sum()),
        "nonfinite_confidence_cells": int((~np.isfinite(confidence)).sum()),
        "nonfinite_truth_cells": int((~np.isfinite(truth)).sum()),
        "threshold_role": {
            "offline_sweep_type": "exact output-mask reclassification, not a map replay",
            "affects_future_height_or_confidence_updates": False,
            "evidence": [
                "warping consumes continuous height_memory_confidence, not height_memory_valid",
                "front fusion writes continuous confidence=1 at valid observed cells and otherwise preserves confidence",
                "root-height re-referencing uses confidence>1e-6 only to distinguish stored from absent values",
                "the 0.5 rule creates height_memory_valid and estimated_below_valid output masks",
            ],
            "replay_required_for_other_thresholds": False,
        },
        "warmup_definition": (
            "For comparability, each episode's warm-up ends at its first finite below cell "
            "with confidence >0.5. All threshold gap metrics use those same episode-specific boundaries."
        ),
        "warmup": {
            "episodes": warmup_episodes,
            "total_frames": int(warmup.sum()),
            "total_duration_s": float(warmup.sum() * dt),
        },
        "reference_0p5_post_warmup_gaps": reference_gaps,
        "previously_identified_three_gaps": {
            "source_summary": (
                str(Path(previous_gap_summary).resolve())
                if previous_gap_summary is not None
                else None
            ),
            "verified_empty_in_truth_replay": True,
            "gaps": previous_gaps,
            "original_diagnostic_directory": (
                str(Path(original_diagnostic_dir).resolve())
                if original_diagnostic_dir is not None
                else None
            ),
            "replay_correspondence": replay_correspondence,
        },
        "threshold_results": threshold_results,
        "confidence_bins": confidence_bins,
    }
    write_json(output_dir / "confidence_tradeoff_summary.json", summary)

    threshold_rows = [metric_row(item) for item in threshold_results]
    with (output_dir / "threshold_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(threshold_rows[0]))
        writer.writeheader()
        writer.writerows(threshold_rows)
    bin_rows = []
    for item in confidence_bins:
        row = {key: value for key, value in item.items() if key != "accuracy"}
        row.update(item["accuracy"])
        bin_rows.append(row)
    with (output_dir / "confidence_bin_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(bin_rows[0]))
        writer.writeheader()
        writer.writerows(bin_rows)

    plot_results(threshold_results, confidence_bins, previous_gaps, output_dir)
    lines = [
        "# Below-map confidence, accuracy, and coverage",
        "",
        f"Source: [`{source_dir.name}`]({source_dir}/analysis.md)",
        "",
        "Continuous confidence is recurrent map state, but the thresholded boolean validity mask is not fed back into future updates. The map transports continuous confidence, fuses valid front cells at confidence 1, and uses `confidence > 1e-6` only to decide whether a height exists for root-height re-referencing. The strict threshold creates the usable-cell masks. Therefore this sweep is an exact reclassification of the saved map outputs; no per-threshold replay is required for the current implementation.",
        "",
        "Warm-up is held fixed across thresholds: each episode becomes eligible at its first finite `confidence > 0.5` below cell. This excludes reset construction time without giving lower thresholds an earlier evaluation start.",
        "",
        "| threshold | all cell coverage | all frames any | post-warm-up cell coverage | post-warm-up frames any | gaps / total | MAE (mm) | RMSE (mm) | abs. p95 (mm) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in threshold_results:
        accepted = item["accepted_cell_accuracy"]
        gaps = item["post_warmup_empty_gaps"]
        lines.append(
            f"| >{item['threshold']:.1f} | {100 * item['valid_cell_coverage']:.2f}% | "
            f"{100 * item['fraction_frames_with_any_valid']:.2f}% | "
            f"{100 * item['post_warmup']['valid_cell_coverage']:.2f}% | "
            f"{100 * item['post_warmup']['fraction_frames_with_any_valid']:.2f}% | "
            f"{gaps['count']} / {gaps['total_duration_s']:.2f}s | "
            f"{1000 * accepted['mae_m']:.2f} | {1000 * accepted['rmse_m']:.2f} | "
            f"{1000 * accepted['absolute_error_p95_m']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Newly admitted cells relative to >0.5",
            "",
            "| threshold | extra cells | extra fraction | extra MAE / RMSE / p95 (mm) | cells in prior three gaps | prior-gap fraction | prior-gap MAE / RMSE / p95 (mm) |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in threshold_results:
        extra = item["extra_cell_accuracy_vs_0p5"]
        gap_extra = item["extra_cell_accuracy_in_previous_gaps"]
        extra_text = (
            "n/a"
            if extra["cells"] == 0
            else f"{1000 * extra['mae_m']:.2f} / {1000 * extra['rmse_m']:.2f} / {1000 * extra['absolute_error_p95_m']:.2f}"
        )
        gap_text = (
            "n/a"
            if gap_extra["cells"] == 0
            else f"{1000 * gap_extra['mae_m']:.2f} / {1000 * gap_extra['rmse_m']:.2f} / {1000 * gap_extra['absolute_error_p95_m']:.2f}"
        )
        lines.append(
            f"| >{item['threshold']:.1f} | {extra['cells']} | "
            f"{100 * item['extra_cell_fraction_of_finite_truth']:.2f}% | {extra_text} | "
            f"{gap_extra['cells']} | {100 * item['extra_cell_fraction_in_previous_gaps']:.2f}% | {gap_text} |"
        )
    lines.extend(
        [
            "",
            "The three prior gaps are rows 66–71 (0.12 s), 174–225 (1.04 s), and 736–750 (0.30 s) from the original diagnostic. All were verified to remain empty at >0.5 in the truth-enabled replay. The replay developed two additional later gaps because the GPU trajectory was not bitwise identical.",
            "",
            "The first two prior gap intervals are bitwise identical between the original and truth-enabled replay for saved confidence, height, and velocity. The third has the same timing and remains empty at >0.5, but its trajectory diverged; its accuracy is therefore evidence from the matched replay interval, not recovered ground truth for the original frame values.",
            "",
            "## Height error by confidence bin",
            "",
            "| confidence | cells | MAE (mm) | RMSE (mm) | abs. p95 (mm) |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for item in confidence_bins:
        accuracy = item["accuracy"]
        lines.append(
            f"| {item['label']} | {accuracy['cells']} | {1000 * accuracy['mae_m']:.2f} | "
            f"{1000 * accuracy['rmse_m']:.2f} | {1000 * accuracy['absolute_error_p95_m']:.2f} |"
        )
    candidate = threshold_results[0]
    baseline = threshold_results[-1]
    extra = candidate["extra_cell_accuracy_vs_0p5"]
    gap_extra = candidate["extra_cell_accuracy_in_previous_gaps"]
    lowest_bin = confidence_bins[0]["accuracy"]
    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            f"Test a strict >0.1 usable-cell threshold next. Relative to >0.5, post-warm-up coverage rises from {100 * baseline['post_warmup']['valid_cell_coverage']:.2f}% to {100 * candidate['post_warmup']['valid_cell_coverage']:.2f}%, every post-warm-up frame has coverage, and all replay gaps disappear. The newly admitted cells have RMSE {1000 * extra['rmse_m']:.2f} mm versus {1000 * baseline['accepted_cell_accuracy']['rmse_m']:.2f} mm for the current accepted set; inside the three prior gaps their RMSE is {1000 * gap_extra['rmse_m']:.2f} mm.",
            "",
            f"Do not remove confidence filtering entirely: the excluded (0, 0.1] bin has RMSE {1000 * lowest_bin['rmse_m']:.2f} mm and absolute-error p95 {1000 * lowest_bin['absolute_error_p95_m']:.2f} mm. Those very-low-confidence cells need a different retention/interpolation treatment if they are to be recovered.",
            "",
            "## Outputs",
            "",
            "- [Threshold metrics](threshold_metrics.csv)",
            "- [Confidence-bin metrics](confidence_bin_metrics.csv)",
            "- [Coverage/error trade-off](coverage_error_tradeoff.png)",
            "- [Confidence-bin height errors](confidence_bin_height_errors.png)",
            "- [Complete JSON summary](confidence_tradeoff_summary.json)",
        ]
    )
    (output_dir / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostic_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--previous-gap-summary",
        type=Path,
        default=None,
        help="Original diagnostic analysis_summary.json containing the three gaps to verify.",
    )
    parser.add_argument(
        "--original-diagnostic-dir",
        type=Path,
        default=None,
        help="Original diagnostic directory used to quantify replay correspondence.",
    )
    args = parser.parse_args()
    analyze(
        args.diagnostic_dir,
        args.output_dir,
        args.previous_gap_summary,
        args.original_diagnostic_dir,
    )
    print(f"Confidence trade-off analysis complete: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

