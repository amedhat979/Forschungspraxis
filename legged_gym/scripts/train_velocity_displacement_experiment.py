#!/usr/bin/env python3
"""Controlled GRU velocity experiment with a yaw-composed displacement loss.

The script deliberately reuses a completed baseline experiment's split,
normalization, architecture, and physical vx/vy targets.  It trains a
longer-window velocity-MSE control and a predeclared set of auxiliary-loss
candidates, selects the auxiliary weight on validation episodes, and only
then evaluates the control and selected model on the previously examined test
split.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from legged_gym.velocity_estimator import VelocityEstimator, load_velocity_estimator


EXPECTED_LAYOUT = [
    ("projected_gravity", 0, 3),
    ("base_ang_vel_body", 3, 6),
    ("joint_pos", 6, 18),
    ("joint_vel", 18, 30),
    ("previous_action", 30, 42),
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--baseline-experiment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sequence-length", type=int, default=150)
    parser.add_argument("--horizons-seconds", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    parser.add_argument("--displacement-weights", type=float, nargs="+", default=[0.1, 0.3, 1.0])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--gradient-clip", type=float, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(name):
    if name == "auto":
        name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return device


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_data(dataset_dir, baseline_dir):
    metadata_path = dataset_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    layout = [(x["name"], int(x["slice"][0]), int(x["slice"][1])) for x in metadata["input_layout"]]
    if layout != EXPECTED_LAYOUT:
        raise ValueError(f"Input layout differs from the baseline contract: {layout}")
    manifest_path = baseline_dir / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metadata_hash = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    if manifest["source"]["metadata_sha256"] != metadata_hash:
        raise ValueError("Dataset metadata hash does not match the baseline split manifest")

    names = (
        "estimator_input", "velocity_label", "base_ang_vel_body",
        "base_quat_world_xyzw", "movement_command", "env_id", "episode_id",
        "episode_step", "episode_end", "terminated", "truncated",
    )
    pieces = {name: [] for name in names}
    chunks = sorted(dataset_dir.glob("chunk_*.npz"))
    if not chunks:
        raise FileNotFoundError(f"No chunks in {dataset_dir}")
    for path in chunks:
        with np.load(path, allow_pickle=False) as chunk:
            for name in names:
                pieces[name].append(chunk[name])
    arrays = {name: np.concatenate(value, axis=0) for name, value in pieces.items()}
    if arrays["estimator_input"].shape != (metadata["sample_count"], 42):
        raise ValueError("Unexpected estimator input shape")

    grouped = defaultdict(list)
    for i, key in enumerate(zip(arrays["env_id"], arrays["episode_id"])):
        grouped[(int(key[0]), int(key[1]))].append(i)
    episodes = {}
    for key, value in grouped.items():
        indices = np.asarray(value, dtype=np.int64)
        expected = np.arange(len(indices), dtype=arrays["episode_step"].dtype)
        if not np.array_equal(arrays["episode_step"][indices], expected):
            raise ValueError(f"Episode {key} is not contiguous")
        episodes[key] = {
            "indices": indices,
            "partial": not bool(arrays["episode_end"][indices[-1]]),
        }

    split = {"train": [], "validation": [], "test": []}
    seen = set()
    for record in manifest["episodes"]:
        key = (int(record["env_id"]), int(record["episode_id"]))
        if key not in episodes or key in seen:
            raise ValueError(f"Invalid or duplicate manifest key {key}")
        split[record["split"]].append(key)
        seen.add(key)
    if seen != set(episodes):
        raise ValueError("Baseline manifest does not partition all episodes")

    with np.load(baseline_dir / "normalization.npz", allow_pickle=False) as normalization:
        mean = normalization["mean"].astype(np.float32)
        std = normalization["std"].astype(np.float32)
    return metadata, manifest, arrays, episodes, split, mean, std


class WindowDataset(Dataset):
    def __init__(self, arrays, episodes, keys, length):
        self.arrays = arrays
        self.episodes = episodes
        self.length = int(length)
        self.windows = []
        for key in keys:
            size = len(episodes[key]["indices"])
            for start in range(0, size, self.length):
                self.windows.append((key, start, min(self.length, size - start)))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, item):
        key, start, count = self.windows[item]
        indices = self.episodes[key]["indices"][start : start + count]
        features = np.zeros((self.length, 42), np.float32)
        target = np.zeros((self.length, 2), np.float32)
        yaw_rate = np.zeros(self.length, np.float32)
        mask = np.zeros(self.length, np.float32)
        features[:count] = self.arrays["estimator_input"][indices]
        target[:count] = self.arrays["velocity_label"][indices, :2]
        yaw_rate[:count] = self.arrays["base_ang_vel_body"][indices, 2]
        mask[:count] = 1.0
        return tuple(torch.from_numpy(x) for x in (features, target, yaw_rate, mask))


def velocity_mse(prediction, target, mask):
    square = (prediction - target).square().sum(-1)
    return (square * mask).sum() / (mask.sum() * 2.0).clamp_min(1.0)


def displacement_loss(prediction, target, yaw_rate, mask, dt, horizon_steps):
    """Mean equivalent-velocity MSE of integrated planar translation errors.

    For a window starting at s, e_k=(vhat_k-v_k)dt is in body frame k.
    theta_{s,k}=sum_{j=s}^{k-1} omega_z,j dt, and the composed error is
    E_{s,h}=sum_k R(theta_{s,k})e_k.  E/(h*dt) is used in the loss so every
    horizon term has (m/s)^2 units and is commensurate with velocity MSE.
    """
    error = prediction - target
    total = prediction.new_zeros(())
    used = 0
    for horizon in horizon_steps:
        if error.shape[1] < horizon:
            continue
        # torch 1.10 unfolds [B,T,2] into [B,N,2,H].
        e = error.unfold(1, horizon, 1).permute(0, 1, 3, 2)
        omega = yaw_rate.unfold(1, horizon, 1)
        valid = mask.unfold(1, horizon, 1).min(-1).values > 0.5
        angle = torch.cumsum(omega * dt, dim=-1) - omega * dt
        c, s = torch.cos(angle), torch.sin(angle)
        rotated = torch.stack((c * e[..., 0] - s * e[..., 1],
                               s * e[..., 0] + c * e[..., 1]), dim=-1)
        equivalent_velocity_error = rotated.sum(-2) / float(horizon)
        square = equivalent_velocity_error.square().sum(-1)
        if valid.any():
            total = total + square[valid].mean() / 2.0
            used += 1
    if not used:
        return prediction.sum() * 0.0
    return total / used


def loss_gradient_checks(dt, horizons, device):
    target = torch.randn(2, max(horizons), 2, device=device)
    yaw = torch.randn(2, max(horizons), device=device)
    mask = torch.ones(2, max(horizons), device=device)
    zero = displacement_loss(target, target, yaw, mask, dt, horizons)
    prediction = (target + 0.1).detach().requires_grad_(True)
    nonzero = displacement_loss(prediction, target, yaw, mask, dt, horizons)
    nonzero.backward()
    return {
        "zero_error_loss": float(zero.item()),
        "nonzero_error_loss": float(nonzero.item()),
        "prediction_gradient_l2": float(prediction.grad.norm().item()),
        "passes": bool(zero.item() == 0.0 and nonzero.item() > 0 and prediction.grad.norm().item() > 0),
    }


def run_epoch(model, loader, device, dt, horizons, weight, optimizer=None, clip=1.0, max_batches=0):
    training = optimizer is not None
    model.train(training)
    sums = defaultdict(float)
    rows = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch_index, batch in enumerate(loader):
            if max_batches and batch_index >= max_batches:
                break
            features, target, yaw, mask = (x.to(device) for x in batch)
            if training:
                optimizer.zero_grad()
            prediction, _ = model(features)
            vel = velocity_mse(prediction, target, mask)
            disp = displacement_loss(prediction, target, yaw, mask, dt, horizons)
            total = vel + weight * disp
            if training:
                total.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
            n = int(mask.sum().item())
            rows += n
            for name, value in (("total", total), ("velocity_mse", vel), ("displacement_loss", disp)):
                sums[name] += float(value.item()) * n
    return {name: value / rows for name, value in sums.items()}


def component_metrics(reference, prediction):
    error = prediction - reference
    result = {"count": int(len(error))}
    for i, name in enumerate(("vx", "vy")):
        result[name] = {
            "mae_mps": float(np.mean(np.abs(error[:, i]))),
            "rmse_mps": float(np.sqrt(np.mean(error[:, i] ** 2))),
            "bias_mps": float(np.mean(error[:, i])),
        }
    return result


def integrate_errors(reference, prediction, yaw_rate, dt, horizon):
    count = len(reference) - horizon + 1
    if count <= 0:
        return np.empty((0, 2), np.float32)
    output = np.empty((count, 2), np.float32)
    velocity_error = prediction - reference
    for start in range(count):
        omega = yaw_rate[start : start + horizon]
        angle = np.cumsum(omega * dt) - omega * dt
        c, s = np.cos(angle), np.sin(angle)
        e = velocity_error[start : start + horizon] * dt
        output[start] = np.stack((c * e[:, 0] - s * e[:, 1],
                                  s * e[:, 0] + c * e[:, 1]), axis=1).sum(0)
    return output


def displacement_metrics(episode_results, dt, horizons, transition_radius_steps=25):
    result = {}
    transition_result = {}
    for horizon_seconds, steps in horizons:
        errors, transition_errors = [], []
        for episode in episode_results:
            value = integrate_errors(episode["target"], episode["prediction"], episode["yaw_rate"], dt, steps)
            if len(value):
                errors.append(value)
                transition_start = episode["transition_mask"][: len(value)]
                transition_errors.append(value[transition_start])
        error = np.concatenate(errors) if errors else np.empty((0, 2))
        norm = np.linalg.norm(error, axis=1)
        result[str(horizon_seconds)] = {
            "horizon_seconds": horizon_seconds,
            "horizon_steps": steps,
            "windows": int(len(error)),
            "x_bias_m": float(np.mean(error[:, 0])),
            "y_bias_m": float(np.mean(error[:, 1])),
            "x_rmse_m": float(np.sqrt(np.mean(error[:, 0] ** 2))),
            "y_rmse_m": float(np.sqrt(np.mean(error[:, 1] ** 2))),
            "norm_mean_m": float(np.mean(norm)),
            "norm_rmse_m": float(np.sqrt(np.mean(norm ** 2))),
            "norm_p50_m": float(np.percentile(norm, 50)),
            "norm_p95_m": float(np.percentile(norm, 95)),
            "norm_max_m": float(np.max(norm)),
        }
        values = [x for x in transition_errors if len(x)]
        if values:
            te = np.concatenate(values)
            tn = np.linalg.norm(te, axis=1)
            transition_result[str(horizon_seconds)] = {
                "windows": int(len(te)), "norm_mean_m": float(np.mean(tn)),
                "norm_rmse_m": float(np.sqrt(np.mean(tn ** 2))),
                "norm_p95_m": float(np.percentile(tn, 95)),
            }
    return result, transition_result


def infer(model, arrays, episodes, keys, device, dt, horizons):
    model.eval()
    results, equivalence = [], 0.0
    with torch.no_grad():
        for key in keys:
            indices = episodes[key]["indices"]
            features = torch.from_numpy(arrays["estimator_input"][indices]).to(device)
            hidden, step = None, []
            for i in range(len(features)):
                value, hidden = model.step(features[i : i + 1], hidden)
                step.append(value.cpu().numpy()[0])
            prediction = np.asarray(step, np.float32)
            sequence, _ = model(features[None])
            equivalence = max(equivalence, float(np.max(np.abs(prediction - sequence[0].cpu().numpy()))))
            command = arrays["movement_command"][indices]
            changes = np.zeros(len(indices), bool)
            # Columns 0/1 are planar commands and column 3 is the sampled
            # heading target.  Column 2 is a derived yaw-rate command that
            # heading control refreshes every step, so it is not a resampling
            # transition and is intentionally excluded here.
            sampled_command = command[:, [0, 1, 3]]
            changes[1:] = np.any(
                np.abs(sampled_command[1:] - sampled_command[:-1]) > 1e-5, axis=1
            )
            transition = np.zeros(len(indices), bool)
            for center in np.flatnonzero(changes):
                transition[max(0, center - 25) : min(len(indices), center + 26)] = True
            results.append({
                "key": key, "target": arrays["velocity_label"][indices, :2],
                "prediction": prediction, "yaw_rate": arrays["base_ang_vel_body"][indices, 2],
                "transition_mask": transition, "partial": episodes[key]["partial"],
            })
    target = np.concatenate([x["target"] for x in results])
    prediction = np.concatenate([x["prediction"] for x in results])
    transition = np.concatenate([x["transition_mask"] for x in results])
    displacement, transition_displacement = displacement_metrics(results, dt, horizons)
    return {
        "instantaneous": component_metrics(target, prediction),
        "motion_transition_definition": "samples within +/-0.5 s of a recorded movement-command change",
        "motion_transition_instantaneous": component_metrics(target[transition], prediction[transition]),
        "displacement": displacement,
        "motion_transition_displacement": transition_displacement,
        "step_vs_full_sequence_max_abs_mps": equivalence,
        "startup_samples_included": True,
        "episodes": len(results),
        "partial_episodes": int(sum(x["partial"] for x in results)),
    }, results


def quaternion_yaw_diagnostic(arrays, episodes, keys, dt):
    residuals = []
    for key in keys:
        index = episodes[key]["indices"]
        x, y, z, w = arrays["base_quat_world_xyzw"][index].T
        yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        if len(yaw) > 1:
            residuals.append(np.diff(yaw) - arrays["base_ang_vel_body"][index[:-1], 2] * dt)
    residual = np.concatenate(residuals)
    return {
        "role": "diagnostic only; neither quaternion nor yaw is an estimator input",
        "comparison": "world-quaternion yaw increment minus body angular-z times dt",
        "count": int(len(residual)),
        "bias_rad": float(np.mean(residual)),
        "rmse_rad": float(np.sqrt(np.mean(residual ** 2))),
        "p95_abs_rad": float(np.percentile(np.abs(residual), 95)),
    }


def new_model(mean, std, architecture, device):
    return VelocityEstimator(
        input_dim=architecture["input_dim"], hidden_size=architecture["hidden_size"],
        mlp_hidden_size=architecture["mlp_hidden_size"], output_dim=architecture["output_dim"],
        input_mean=torch.from_numpy(mean), input_std=torch.from_numpy(std),
    ).to(device)


def train_one(name, weight, settings, arrays, episodes, split, mean, std, metadata, output_dir, device):
    set_seed(settings["seed"])
    model = new_model(mean, std, settings["architecture"], device)
    train_set = WindowDataset(arrays, episodes, split["train"], settings["sequence_length"])
    val_set = WindowDataset(arrays, episodes, split["validation"], settings["sequence_length"])
    generator = torch.Generator().manual_seed(settings["seed"])
    train_loader = DataLoader(train_set, batch_size=settings["batch_size"], shuffle=True,
                              num_workers=0, generator=generator)
    val_loader = DataLoader(val_set, batch_size=settings["batch_size"], shuffle=False, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    model_dir = output_dir / "models" / name
    model_dir.mkdir(parents=True)
    best, stale, history = math.inf, 0, []
    checkpoint_path = model_dir / "best_model.pt"
    maximum = 1 if settings["smoke_test"] else settings["max_epochs"]
    max_batches = 2 if settings["smoke_test"] else 0
    for epoch in range(1, maximum + 1):
        started = time.time()
        train = run_epoch(model, train_loader, device, settings["dt"], settings["horizon_steps"],
                          weight, optimizer, settings["gradient_clip"], max_batches)
        validation = run_epoch(model, val_loader, device, settings["dt"], settings["horizon_steps"],
                               weight, max_batches=max_batches)
        row = {"epoch": epoch, **{"train_" + k: v for k, v in train.items()},
               **{"validation_" + k: v for k, v in validation.items()},
               "elapsed_s": time.time() - started}
        history.append(row)
        print(f"{name} epoch {epoch:03d}: train={train['total']:.7f} val={validation['total']:.7f}", flush=True)
        if validation["total"] < best - 1e-8:
            best, stale = validation["total"], 0
            torch.save({
                "model_state_dict": model.state_dict(), "model_config": model.model_config(),
                "best_epoch": epoch, "best_validation_mse": validation["velocity_mse"],
                "best_validation_objective": best, "displacement_weight": weight,
                "input_layout": metadata["input_layout"], "target_layout": metadata["label_layout"][:2],
                "split_manifest": "../../split_manifest.json",
            }, checkpoint_path)
        else:
            stale += 1
            if stale >= settings["patience"]:
                break
    fields = list(history[0])
    with (model_dir / "loss_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(history)
    return checkpoint_path, history


def plot_outputs(histories, test_metrics, output_dir):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for name, history in histories.items():
        axes[0].plot([x["epoch"] for x in history], [x["validation_velocity_mse"] for x in history], label=name)
        axes[1].plot([x["epoch"] for x in history], [x["validation_displacement_loss"] for x in history], label=name)
    axes[0].set(title="Validation velocity MSE", xlabel="epoch", ylabel="(m/s)^2")
    axes[1].set(title="Validation integrated-displacement loss", xlabel="epoch", ylabel="equivalent (m/s)^2")
    for axis in axes: axis.grid(alpha=.25); axis.legend(fontsize=8)
    figure.savefig(output_dir / "validation_loss_curves.png", dpi=160); plt.close(figure)

    names = list(test_metrics)
    horizons = ["1.0", "2.0", "3.0"]
    x = np.arange(len(horizons)); width = .8 / len(names)
    figure, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for i, name in enumerate(names):
        values = [test_metrics[name]["displacement"][h]["norm_rmse_m"] for h in horizons]
        axis.bar(x + (i - (len(names)-1)/2)*width, values, width, label=name)
    axis.set(xticks=x, xticklabels=[h + " s" for h in horizons], ylabel="translation-error norm RMSE (m)",
             title="Reused held-out episodes: cumulative translation error")
    axis.grid(axis="y", alpha=.25); axis.legend()
    figure.savefig(output_dir / "test_displacement_comparison.png", dpi=160); plt.close(figure)


def main():
    args = parse_args()
    dataset = args.dataset.resolve(); baseline = args.baseline_experiment.resolve(); output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    metadata, manifest, arrays, episodes, split, mean, std = load_data(dataset, baseline)
    baseline_config = json.loads((baseline / "training_config.json").read_text())
    settings = {
        "seed": baseline_config["seed"] if args.seed is None else args.seed,
        "architecture": baseline_config["architecture"],
        "sequence_length": args.sequence_length,
        "batch_size": baseline_config["batch_size"] if args.batch_size is None else args.batch_size,
        "learning_rate": baseline_config["learning_rate"] if args.learning_rate is None else args.learning_rate,
        "max_epochs": baseline_config["max_epochs"] if args.max_epochs is None else args.max_epochs,
        "patience": baseline_config["patience"] if args.patience is None else args.patience,
        "gradient_clip": baseline_config["gradient_norm_clip"] if args.gradient_clip is None else args.gradient_clip,
        "dt": float(metadata["control_dt_s"]), "smoke_test": args.smoke_test,
    }
    settings["horizon_steps"] = [int(round(x / settings["dt"])) for x in args.horizons_seconds]
    if max(settings["horizon_steps"]) > settings["sequence_length"]:
        raise ValueError("The longest displacement horizon exceeds the training window")
    device = resolve_device(args.device)

    # This plan is written before any optimization so the candidate set and
    # selection rule cannot be changed in response to test results.
    candidate_plan = {
        "declared_before_training": True,
        "control_weight": 0.0,
        "candidate_weights": args.displacement_weights,
        "selection_split": "validation episodes only",
        "selection_metric": "mean over 1/2/3 s of validation translation-error norm RMSE divided by horizon duration",
        "test_split_status": "previously examined in the baseline study; reused development comparison, not untouched confirmation",
    }
    write_json(output / "candidate_plan.json", candidate_plan)
    shutil.copy2(baseline / "split_manifest.json", output / "split_manifest.json")
    shutil.copy2(baseline / "normalization.npz", output / "normalization.npz")
    if sha256(baseline / "split_manifest.json") != sha256(output / "split_manifest.json"):
        raise RuntimeError("Split-manifest copy is not byte-identical")
    if sha256(baseline / "normalization.npz") != sha256(output / "normalization.npz"):
        raise RuntimeError("Normalization copy is not byte-identical")

    checks = loss_gradient_checks(settings["dt"], settings["horizon_steps"], device)
    if not checks["passes"]:
        raise RuntimeError(f"Displacement-loss gradient check failed: {checks}")
    write_json(output / "loss_gradient_checks.json", checks)
    write_json(output / "orientation_diagnostic.json",
               quaternion_yaw_diagnostic(arrays, episodes, split["train"], settings["dt"]))

    names_and_weights = [("long_window_velocity_control", 0.0)] + [
        ("displacement_weight_" + str(weight).replace(".", "p"), float(weight))
        for weight in args.displacement_weights
    ]
    histories, checkpoints, validation = {}, {}, {}
    horizons = list(zip(args.horizons_seconds, settings["horizon_steps"]))
    for name, weight in names_and_weights:
        checkpoint, history = train_one(name, weight, settings, arrays, episodes, split, mean, std,
                                        metadata, output, device)
        histories[name] = history; checkpoints[name] = checkpoint
        model, _ = load_velocity_estimator(checkpoint, device)
        validation[name], _ = infer(model, arrays, episodes, split["validation"], device,
                                    settings["dt"], horizons)
        write_json(output / "models" / name / "validation_metrics.json", validation[name])

    candidate_names = [name for name, weight in names_and_weights if weight > 0]
    def selection_score(name):
        return float(np.mean([
            validation[name]["displacement"][str(h)]["norm_rmse_m"] / h
            for h in args.horizons_seconds
        ]))
    selected = min(candidate_names, key=selection_score)
    selection = {"selected_model": selected, "scores_mps": {name: selection_score(name) for name in candidate_names}}
    write_json(output / "validation_selection.json", selection)

    evaluation_names = ["original_baseline", "long_window_velocity_control", selected]
    evaluation_paths = {
        "original_baseline": baseline / "best_model.pt",
        "long_window_velocity_control": checkpoints["long_window_velocity_control"],
        selected: checkpoints[selected],
    }
    test_metrics, test_results = {}, {}
    for name in evaluation_names:
        model, _ = load_velocity_estimator(evaluation_paths[name], device)
        test_metrics[name], test_results[name] = infer(model, arrays, episodes, split["test"], device,
                                                       settings["dt"], horizons)
        test_metrics[name]["checkpoint"] = str(evaluation_paths[name].resolve())
    write_json(output / "reused_test_metrics.json", {
        "evaluation_status": "episode-held-out split reused after prior examination; development evidence only",
        "models": test_metrics,
    })
    plot_outputs(histories, test_metrics, output)

    config = {
        **settings, "device": str(device), "dataset": str(dataset), "baseline_experiment": str(baseline),
        "baseline_split_sha256": sha256(baseline / "split_manifest.json"),
        "copied_split_sha256": sha256(output / "split_manifest.json"),
        "baseline_normalization_sha256": sha256(baseline / "normalization.npz"),
        "copied_normalization_sha256": sha256(output / "normalization.npz"),
        "input_layout": metadata["input_layout"], "target": "velocity_label[:, :2], full body frame, m/s",
        "training_windows": "non-overlapping causal 150-step windows; right padding masked; hidden state zero at each window",
        "continuous_inference": "hidden state starts at zero and is carried within each episode only",
        "loss_formula": "L = MSE(vhat,v) + lambda*mean_h MSE(sum_k R(sum_{j<k} omega_z,j dt)*(vhat_k-v_k)dt/(h dt), 0)",
        "loss_frame": "window-start yaw-aligned frame matching composition of the map inverse-warp translations",
        "loss_units": "both terms are (m/s)^2; raw evaluation displacement errors are metres",
        "orientation_role": "base_ang_vel_body z and quaternion are labels/diagnostics only and are not added to the 42D input (angular velocity was already an input)",
        "dependencies": {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
                         "numpy": np.__version__, "matplotlib": matplotlib.__version__,
                         "cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available()},
        "selected_model": selected, "selected_checkpoint": str(checkpoints[selected].resolve()),
    }
    write_json(output / "configuration.json", config)
    (output / "README.md").write_text(
        "# Cumulative-translation velocity experiment\n\n"
        "This controlled experiment reuses the baseline split, normalization, architecture, and 42 raw features. "
        "It compares a 3 s velocity-MSE control with validation-selected auxiliary integrated-displacement loss. "
        "The test split was previously inspected and is therefore reported as reused development evaluation.\n\n"
        "Training-window hidden state is zero-initialized independently; continuous evaluation carries state over each episode. "
        "No window or recurrent state crosses an episode boundary.\n",
        encoding="utf-8")
    print(json.dumps({"output": str(output), "selected": selected, "selection": selection,
                      "test": test_metrics}, indent=2))


if __name__ == "__main__":
    main()
