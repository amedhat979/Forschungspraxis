#!/usr/bin/env python3
"""Aggregate paired height-memory coverage analyses across independent seeds."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CELL_COUNT = 66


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


def describe(values):
    values = np.asarray([value for value in values if value is not None], dtype=np.float64)
    if len(values) == 0:
        return {"count": 0, "mean": None, "sample_std": None, "min": None, "max": None}
    return {
        "count": int(len(values)),
        "mean": float(values.mean()),
        "sample_std": float(values.std(ddof=1)) if len(values) > 1 else None,
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def pooled_errors(error_parts):
    count = sum(part[0] for part in error_parts)
    if count == 0:
        return {"common_cells": 0}
    ref_abs = sum(part[1] for part in error_parts)
    ref_sq = sum(part[2] for part in error_parts)
    est_abs = sum(part[3] for part in error_parts)
    est_sq = sum(part[4] for part in error_parts)
    ref_mae = ref_abs / count
    ref_rmse = math.sqrt(ref_sq / count)
    est_mae = est_abs / count
    est_rmse = math.sqrt(est_sq / count)
    return {
        "common_cells": int(count),
        "reference_mae_m": ref_mae,
        "reference_rmse_m": ref_rmse,
        "estimator_mae_m": est_mae,
        "estimator_rmse_m": est_rmse,
        "delta_mae_m": est_mae - ref_mae,
        "delta_rmse_m": est_rmse - ref_rmse,
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                return digest.hexdigest()
            digest.update(block)


def command_lines(root, seeds, manifest):
    checkpoint = manifest["checkpoint"]
    policy_run = manifest["policy_run"]
    lines = [
        "# Run from /home/madhout/repos/MGDP/legged_gym in the active MGDP environment.",
        "# Every rollout and analysis output directory must be fresh.",
        "",
    ]
    for seed in seeds:
        rollout = root / "rollouts" / f"seed_{seed}"
        analysis = root / "analysis" / f"seed_{seed}"
        lines.extend(
            [
                (
                    "python scripts/evaluate_paired_height_memory.py "
                    "--task random_dog_stage1 --algo MGDP "
                    f"--resume_name {policy_run} --checkpoint_model model_10000.pt "
                    f"--load_world_model_path {manifest['world_model_run']} "
                    "--num_envs 4 --sim_device cuda:0 --render_device 0 "
                    f"--graphics_device_num 0 --headless --seed {seed} "
                    "--paired_height_eval "
                    f"--paired_height_eval_dir {rollout} "
                    f"--paired_height_eval_checkpoint {checkpoint} "
                    "--paired_height_eval_duration 42.0 "
                    "--paired_height_eval_source estimator "
                    "--paired_height_eval_command_resampling_time 2.0 "
                    "--paired_height_eval_stop_probability 0.2 "
                    "--paired_height_eval_identity_tolerance 1e-6"
                ),
                f"python scripts/inspect_paired_height_memory.py {rollout}",
                (
                    f"python scripts/analyze_paired_height_coverage.py {rollout} "
                    f"--output-dir {analysis}"
                ),
                "",
            ]
        )
    lines.append(f"python scripts/summarize_paired_height_multiseed.py {root}")
    return lines


def main(args):
    root = args.experiment_dir.resolve()
    manifest = json.loads((root / "seed_manifest.json").read_text())
    seeds = [int(seed) for seed in manifest["seeds"]]
    checkpoint = Path(manifest["checkpoint"])
    actual_checkpoint_hash = sha256(checkpoint)
    if actual_checkpoint_hash != manifest["checkpoint_sha256"]:
        raise RuntimeError("Frozen checkpoint hash changed")

    per_seed = []
    per_episode = []
    pooled_parts = {1: [], 5: [], 10: []}
    pooled_counts = {
        "rows": 0,
        "reference_valid_cells": 0,
        "estimator_valid_cells": 0,
        "common_valid_cells": 0,
        "both_empty_frames": 0,
        "reference_only_nonempty_frames": 0,
        "estimator_only_nonempty_frames": 0,
        "both_nonempty_no_overlap_frames": 0,
        "common_valid_frames": 0,
    }
    configuration_mismatches = []
    completed_seeds = []

    for seed in seeds:
        rollout_dir = root / "rollouts" / f"seed_{seed}"
        analysis_dir = root / "analysis" / f"seed_{seed}"
        configuration = json.loads((rollout_dir / "configuration.json").read_text())
        metrics = json.loads((rollout_dir / "metrics.json").read_text())
        inspection = json.loads((rollout_dir / "inspection.json").read_text())
        coverage = json.loads((analysis_dir / "coverage_analysis.json").read_text())
        with np.load(rollout_dir / "rollout.npz", allow_pickle=False) as stored:
            data = {name: stored[name] for name in stored.files}

        expected = {
            "seed": seed,
            "num_envs": 4,
            "requested_duration_s": 42.0,
            "command_resampling_time_s": 2.0,
            "stop_probability": 0.2,
            "velocity_source": "estimator",
            "checkpoint": str(checkpoint.resolve()),
        }
        for name, value in expected.items():
            if configuration.get(name) != value:
                configuration_mismatches.append(
                    {"seed": seed, "field": name, "expected": value, "actual": configuration.get(name)}
                )
        if len(data["env_id"]) != 8400:
            configuration_mismatches.append(
                {"seed": seed, "field": "rows", "expected": 8400, "actual": len(data["env_id"])}
            )
        completed_seeds.append(seed)

        reference_valid = data["reference_below_valid"]
        estimator_valid = data["estimator_below_valid"]
        common = reference_valid & estimator_valid
        common_count = common.sum(axis=(1, 2))
        reference_coverage = float(reference_valid.mean())
        estimator_coverage = float(estimator_valid.mean())
        threshold_map = {
            int(item["minimum_common_cells_per_frame"]): item
            for item in coverage["paired_error_by_common_cell_threshold"]
        }
        frame_availability = coverage["frame_availability"]
        longest = coverage["reference_valid_estimator_empty_stretches"]["longest_overall"]
        seed_row = {
            "seed": seed,
            "rollout_sha256": sha256(rollout_dir / "rollout.npz"),
            "rows": int(len(data["env_id"])),
            "episodes": int(metrics["episodes"]),
            "completed_episodes": int(metrics["completed_episodes"]),
            "reference_coverage": reference_coverage,
            "estimator_coverage": estimator_coverage,
            "coverage_difference_percentage_points": (estimator_coverage - reference_coverage) * 100.0,
            "common_coverage": float(common.mean()),
            "both_empty_frames": frame_availability["both_empty"]["frames"],
            "reference_only_nonempty_frames": frame_availability["reference_only_nonempty"]["frames"],
            "estimator_only_nonempty_frames": frame_availability["estimator_only_nonempty"]["frames"],
            "both_nonempty_no_overlap_frames": frame_availability["both_nonempty_no_overlap"]["frames"],
            "common_valid_frames": frame_availability["at_least_one_common"]["frames"],
            "paired_mae": metrics["map_metrics_on_common_valid_cells"],
            "minimum_5_common_cells": threshold_map[5],
            "minimum_10_common_cells": threshold_map[10],
            "longest_reference_valid_estimator_empty_stretch": longest[0] if longest else None,
            "episode_boundary_continuity_pass": inspection["episode_boundary_continuity"]["pass"],
        }
        per_seed.append(seed_row)

        pooled_counts["rows"] += len(data["env_id"])
        pooled_counts["reference_valid_cells"] += int(reference_valid.sum())
        pooled_counts["estimator_valid_cells"] += int(estimator_valid.sum())
        pooled_counts["common_valid_cells"] += int(common.sum())
        pooled_counts["both_empty_frames"] += frame_availability["both_empty"]["frames"]
        pooled_counts["reference_only_nonempty_frames"] += frame_availability["reference_only_nonempty"]["frames"]
        pooled_counts["estimator_only_nonempty_frames"] += frame_availability["estimator_only_nonempty"]["frames"]
        pooled_counts["both_nonempty_no_overlap_frames"] += frame_availability["both_nonempty_no_overlap"]["frames"]
        pooled_counts["common_valid_frames"] += frame_availability["at_least_one_common"]["frames"]

        reference_error = data["reference_below_height"] - data["true_below_height"]
        estimator_error = data["estimator_below_height"] - data["true_below_height"]
        for minimum in pooled_parts:
            retained_rows = common_count >= minimum
            retained_common = common & retained_rows[:, None, None]
            ref = reference_error[retained_common].astype(np.float64)
            est = estimator_error[retained_common].astype(np.float64)
            pooled_parts[minimum].append(
                (
                    len(ref),
                    float(np.abs(ref).sum()),
                    float(np.square(ref).sum()),
                    float(np.abs(est).sum()),
                    float(np.square(est).sum()),
                )
            )

        longest_by_key = {
            (item["env_id"], item["episode_id"]): item["longest"]
            for item in coverage["reference_valid_estimator_empty_stretches"]["longest_by_episode"]
        }
        for episode in coverage["first_coverage_by_episode"]:
            key = (episode["env_id"], episode["episode_id"])
            per_episode.append(
                {
                    "seed": seed,
                    "env_id": episode["env_id"],
                    "episode_id": episode["episode_id"],
                    "partial": episode["partial"],
                    "termination": episode["termination"],
                    "frames": episode["frames"],
                    "recorded_duration_s": episode["recorded_duration_s"],
                    "reference_first_valid_s": episode["first_valid_time_since_reset"]["reference_s"],
                    "estimator_first_valid_s": episode["first_valid_time_since_reset"]["estimator_s"],
                    "common_first_valid_s": episode["first_valid_time_since_reset"]["common_s"],
                    "ended_before_reference_coverage": episode["first_valid_time_since_reset"]["reference_s"] is None,
                    "ended_before_estimator_coverage": episode["first_valid_time_since_reset"]["estimator_s"] is None,
                    "ended_before_common_coverage": episode["first_valid_time_since_reset"]["common_s"] is None,
                    "reference_coverage": episode["coverage"]["reference_cell_coverage"],
                    "estimator_coverage": episode["coverage"]["estimator_cell_coverage"],
                    "coverage_difference_percentage_points": (
                        episode["coverage"]["estimator_cell_coverage"]
                        - episode["coverage"]["reference_cell_coverage"]
                    )
                    * 100.0,
                    "common_coverage": episode["coverage"]["common_cell_coverage"],
                    "frames_with_any_common_fraction": episode["coverage"]["fraction_frames_with_any_common"],
                    "delta_mae_m": episode["paired_height_error"]["delta_mae_m"],
                    "delta_rmse_m": episode["paired_height_error"]["delta_rmse_m"],
                    "common_cells": episode["paired_height_error"]["common_cells"],
                    "longest_reference_valid_estimator_empty_stretch": longest_by_key[key],
                }
            )

    total_cells = pooled_counts["rows"] * CELL_COUNT
    pooled = {
        **pooled_counts,
        "total_cells": total_cells,
        "reference_coverage": pooled_counts["reference_valid_cells"] / total_cells,
        "estimator_coverage": pooled_counts["estimator_valid_cells"] / total_cells,
        "coverage_difference_percentage_points": (
            pooled_counts["estimator_valid_cells"] - pooled_counts["reference_valid_cells"]
        )
        / total_cells
        * 100.0,
        "common_coverage": pooled_counts["common_valid_cells"] / total_cells,
        "height_errors_by_minimum_common_cells": {
            str(minimum): pooled_errors(parts) for minimum, parts in pooled_parts.items()
        },
    }

    seed_statistics = {
        "coverage_difference_percentage_points": describe(
            [item["coverage_difference_percentage_points"] for item in per_seed]
        ),
        "delta_mae_m": describe(
            [item["paired_mae"]["delta_mae_m"] for item in per_seed]
        ),
        "delta_rmse_m": describe(
            [item["paired_mae"]["delta_rmse_m"] for item in per_seed]
        ),
        "minimum_5_common_delta_rmse_m": describe(
            [item["minimum_5_common_cells"]["paired_height_error"]["delta_rmse_m"] for item in per_seed]
        ),
        "minimum_10_common_delta_rmse_m": describe(
            [item["minimum_10_common_cells"]["paired_height_error"]["delta_rmse_m"] for item in per_seed]
        ),
    }
    covered_episodes = [item for item in per_episode if item["common_cells"] > 0]
    episode_statistics = {
        "episodes_total": len(per_episode),
        "episodes_completed": sum(not item["partial"] for item in per_episode),
        "episodes_partial": sum(item["partial"] for item in per_episode),
        "ended_before_common_coverage_completed": sum(
            item["ended_before_common_coverage"] and not item["partial"] for item in per_episode
        ),
        "ended_before_common_coverage_partial": sum(
            item["ended_before_common_coverage"] and item["partial"] for item in per_episode
        ),
        "coverage_difference_percentage_points": describe(
            [item["coverage_difference_percentage_points"] for item in per_episode]
        ),
        "delta_rmse_m_on_episodes_with_common_cells": describe(
            [item["delta_rmse_m"] for item in covered_episodes]
        ),
        "episodes_estimator_coverage_lower": sum(
            item["coverage_difference_percentage_points"] < 0 for item in per_episode
        ),
        "episodes_estimator_coverage_higher": sum(
            item["coverage_difference_percentage_points"] > 0 for item in per_episode
        ),
        "episodes_coverage_equal": sum(
            item["coverage_difference_percentage_points"] == 0 for item in per_episode
        ),
        "episodes_estimator_rmse_lower": sum(
            item["delta_rmse_m"] is not None and item["delta_rmse_m"] < 0
            for item in per_episode
        ),
        "episodes_estimator_rmse_higher": sum(
            item["delta_rmse_m"] is not None and item["delta_rmse_m"] > 0
            for item in per_episode
        ),
    }

    loss_episodes = sorted(
        [item for item in per_episode if item["coverage_difference_percentage_points"] < 0],
        key=lambda item: item["coverage_difference_percentage_points"],
    )
    total_episode_loss = sum(-item["coverage_difference_percentage_points"] for item in loss_episodes)
    concentration = {
        "largest_coverage_loss_episodes": loss_episodes[:10],
        "share_of_summed_episode_percentage_point_loss_in_largest_5": (
            sum(-item["coverage_difference_percentage_points"] for item in loss_episodes[:5])
            / total_episode_loss
            if total_episode_loss
            else None
        ),
    }

    report = {
        "seed_manifest": manifest,
        "completed_seeds": completed_seeds,
        "failures": manifest.get("failures", []),
        "configuration_mismatches": configuration_mismatches,
        "checkpoint_sha256_verified": actual_checkpoint_hash,
        "per_seed": per_seed,
        "per_episode": per_episode,
        "seed_as_unit_summary": seed_statistics,
        "episode_as_unit_summary": episode_statistics,
        "episode_concentration": concentration,
        "pooled_cell_weighted": pooled,
        "interpretation_flags": {
            "estimator_coverage_lower_in_every_seed": all(
                item["coverage_difference_percentage_points"] < 0 for item in per_seed
            ),
            "common_cell_rmse_delta_negative_in_every_seed": all(
                item["paired_mae"]["delta_rmse_m"] < 0 for item in per_seed
            ),
            "minimum_5_common_rmse_delta_negative_in_every_seed": all(
                item["minimum_5_common_cells"]["paired_height_error"]["delta_rmse_m"] < 0
                for item in per_seed
            ),
            "minimum_10_common_rmse_delta_negative_in_every_seed": all(
                item["minimum_10_common_cells"]["paired_height_error"]["delta_rmse_m"] < 0
                for item in per_seed
            ),
        },
        "statistical_unit_note": (
            "Frames are temporally correlated. Spread is reported across five seeds and across "
            "whole episodes; pooled values are descriptive cell-weighted metrics, not independent-frame inference."
        ),
    }
    write_json(root / "multiseed_summary.json", report)

    seed_csv = root / "per_seed_summary.csv"
    with seed_csv.open("w", newline="", encoding="utf-8") as stream:
        fields = [
            "seed", "rollout_sha256", "rows", "episodes", "completed_episodes", "reference_coverage",
            "estimator_coverage", "coverage_difference_percentage_points", "common_coverage",
            "both_empty_frames", "reference_only_nonempty_frames", "estimator_only_nonempty_frames",
            "both_nonempty_no_overlap_frames", "common_valid_frames", "reference_mae_m",
            "estimator_mae_m", "delta_mae_m", "reference_rmse_m", "estimator_rmse_m",
            "delta_rmse_m", "minimum_5_retained_frames", "minimum_5_reference_rmse_m",
            "minimum_5_estimator_rmse_m", "minimum_5_delta_rmse_m",
            "minimum_10_retained_frames", "minimum_10_reference_rmse_m",
            "minimum_10_estimator_rmse_m", "minimum_10_delta_rmse_m",
            "longest_gap_duration_s", "longest_gap_reference_cells_min",
            "longest_gap_reference_cells_mean", "longest_gap_reference_cells_max",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in per_seed:
            base = {name: item[name] for name in fields[:14]}
            base.update(
                {
                    "reference_mae_m": item["paired_mae"]["reference_mae_m"],
                    "estimator_mae_m": item["paired_mae"]["estimator_mae_m"],
                    "delta_mae_m": item["paired_mae"]["delta_mae_m"],
                    "reference_rmse_m": item["paired_mae"]["reference_rmse_m"],
                    "estimator_rmse_m": item["paired_mae"]["estimator_rmse_m"],
                    "delta_rmse_m": item["paired_mae"]["delta_rmse_m"],
                    "minimum_5_retained_frames": item["minimum_5_common_cells"]["retained_frames"],
                    "minimum_5_reference_rmse_m": item["minimum_5_common_cells"]["paired_height_error"]["reference_rmse_m"],
                    "minimum_5_estimator_rmse_m": item["minimum_5_common_cells"]["paired_height_error"]["estimator_rmse_m"],
                    "minimum_5_delta_rmse_m": item["minimum_5_common_cells"]["paired_height_error"]["delta_rmse_m"],
                    "minimum_10_retained_frames": item["minimum_10_common_cells"]["retained_frames"],
                    "minimum_10_reference_rmse_m": item["minimum_10_common_cells"]["paired_height_error"]["reference_rmse_m"],
                    "minimum_10_estimator_rmse_m": item["minimum_10_common_cells"]["paired_height_error"]["estimator_rmse_m"],
                    "minimum_10_delta_rmse_m": item["minimum_10_common_cells"]["paired_height_error"]["delta_rmse_m"],
                    "longest_gap_duration_s": item["longest_reference_valid_estimator_empty_stretch"]["duration_s"],
                    "longest_gap_reference_cells_min": item["longest_reference_valid_estimator_empty_stretch"]["reference_valid_cells_min"],
                    "longest_gap_reference_cells_mean": item["longest_reference_valid_estimator_empty_stretch"]["reference_valid_cells_mean"],
                    "longest_gap_reference_cells_max": item["longest_reference_valid_estimator_empty_stretch"]["reference_valid_cells_max"],
                }
            )
            writer.writerow(base)

    episode_csv = root / "per_episode_summary.csv"
    with episode_csv.open("w", newline="", encoding="utf-8") as stream:
        fields = [name for name in per_episode[0] if name != "longest_reference_valid_estimator_empty_stretch"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in per_episode:
            writer.writerow({name: item[name] for name in fields})

    gap_csv = root / "reference_valid_estimator_empty_stretches.csv"
    with gap_csv.open("w", newline="", encoding="utf-8") as stream:
        fields = [
            "seed", "env_id", "episode_id", "partial", "termination", "start_time_since_reset_s",
            "end_time_since_reset_s", "frames", "duration_s", "reference_valid_cells_min",
            "reference_valid_cells_mean", "reference_valid_cells_max",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for episode in per_episode:
            stretch = episode["longest_reference_valid_estimator_empty_stretch"]
            if stretch is None:
                continue
            writer.writerow(
                {
                    "seed": episode["seed"],
                    "env_id": episode["env_id"],
                    "episode_id": episode["episode_id"],
                    "partial": episode["partial"],
                    "termination": episode["termination"],
                    **{name: stretch[name] for name in fields[5:]},
                }
            )

    commands = command_lines(root, seeds, manifest)
    (root / "reproduction_commands.sh").write_text("\n".join(commands) + "\n", encoding="utf-8")

    x = np.arange(len(per_seed))
    figure, axes = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=True)
    axes[0].bar(x, [item["coverage_difference_percentage_points"] for item in per_seed])
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set(ylabel="estimator - reference (pp)", title="Below-crop coverage difference by seed")
    width = 0.25
    for offset, minimum, label in ((-width, 1, ">=1"), (0.0, 5, ">=5"), (width, 10, ">=10")):
        if minimum == 1:
            values = [item["paired_mae"]["delta_rmse_m"] * 1000 for item in per_seed]
        else:
            key = "minimum_5_common_cells" if minimum == 5 else "minimum_10_common_cells"
            values = [item[key]["paired_height_error"]["delta_rmse_m"] * 1000 for item in per_seed]
        axes[1].bar(x + offset, values, width=width, label=f"{label} common cells")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set(ylabel="estimator - reference RMSE (mm)", xlabel="seed")
    axes[1].legend()
    for axis in axes:
        axis.set_xticks(x)
        axis.set_xticklabels([str(seed) for seed in seeds])
        axis.grid(True, axis="y", alpha=0.25)
    figure.savefig(root / "multiseed_paired_differences.png", dpi=160)
    plt.close(figure)

    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"Multi-seed summary: {root}")


if __name__ == "__main__":
    main(parse_args())
