#!/usr/bin/env python3
"""Train and evaluate the standalone GRU -> MLP body-velocity estimator."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from legged_gym.velocity_estimator import VelocityEstimator, load_velocity_estimator


EXPECTED_INPUT_LAYOUT = [
    ("projected_gravity", 0, 3),
    ("base_ang_vel_body", 3, 6),
    ("joint_pos", 6, 18),
    ("joint_vel", 18, 30),
    ("previous_action", 30, 42),
]
MOTION_THRESHOLD_MPS = 0.1


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--sequence-length", type=int, default=50)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--mlp-hidden-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    return parser.parse_args()


def json_dump(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def set_reproducibility(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested):
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return device


def validate_schema(metadata):
    layout = [
        (item["name"], int(item["slice"][0]), int(item["slice"][1]))
        for item in metadata["input_layout"]
    ]
    if layout != EXPECTED_INPUT_LAYOUT:
        raise ValueError(f"Unexpected estimator input layout: {layout}")
    input_spec = metadata["schema"]["estimator_input"]
    label_spec = metadata["schema"]["velocity_label"]
    if input_spec["shape"] != [42] or input_spec["role"] != "estimator_input":
        raise ValueError(f"Expected a 42D estimator_input, got {input_spec}")
    if label_spec["shape"] != [3] or label_spec.get("frame") != "full body frame":
        raise ValueError(f"Expected full-body [vx,vy,vz] labels, got {label_spec}")


def load_dataset(dataset_dir):
    metadata_path = dataset_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    validate_schema(metadata)
    chunks = sorted(dataset_dir.glob("chunk_*.npz"))
    if not chunks:
        raise FileNotFoundError(f"No chunk_*.npz files in {dataset_dir}")

    names = (
        "estimator_input",
        "velocity_label",
        "env_id",
        "episode_id",
        "episode_step",
        "episode_end",
        "terminated",
        "truncated",
    )
    pieces = {name: [] for name in names}
    chunk_records = []
    for chunk_path in chunks:
        with np.load(chunk_path, allow_pickle=False) as chunk:
            for name in names:
                pieces[name].append(chunk[name])
            chunk_records.append(
                {"name": chunk_path.name, "size_bytes": chunk_path.stat().st_size}
            )
    arrays = {name: np.concatenate(values, axis=0) for name, values in pieces.items()}
    if len(arrays["estimator_input"]) != metadata["sample_count"]:
        raise ValueError("Loaded row count differs from metadata")
    if arrays["estimator_input"].shape[1] != 42:
        raise ValueError("estimator_input is not 42-dimensional")
    if not np.isfinite(arrays["estimator_input"]).all():
        raise ValueError("Non-finite estimator inputs")
    if not np.isfinite(arrays["velocity_label"][:, :2]).all():
        raise ValueError("Non-finite vx/vy targets")

    episode_lists = defaultdict(list)
    for index, key in enumerate(zip(arrays["env_id"], arrays["episode_id"])):
        episode_lists[(int(key[0]), int(key[1]))].append(index)
    episodes = {}
    for key, indices_list in episode_lists.items():
        indices = np.asarray(indices_list, dtype=np.int64)
        steps = arrays["episode_step"][indices]
        if not np.array_equal(steps, np.arange(len(indices), dtype=steps.dtype)):
            raise ValueError(f"Non-contiguous episode_step values for episode {key}")
        if np.any(arrays["env_id"][indices] != key[0]) or np.any(
            arrays["episode_id"][indices] != key[1]
        ):
            raise ValueError(f"Episode grouping failed for {key}")
        ended = bool(arrays["episode_end"][indices[-1]])
        episodes[key] = {
            "indices": indices,
            "samples": int(len(indices)),
            "partial": not ended,
            "termination": (
                "timeout"
                if ended and bool(arrays["truncated"][indices[-1]])
                else "contact"
                if ended and bool(arrays["terminated"][indices[-1]])
                else "collection_end"
            ),
        }

    metadata_digest = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    source = {
        "dataset_path": str(dataset_dir.resolve()),
        "metadata_sha256": metadata_digest,
        "sample_count": int(metadata["sample_count"]),
        "chunks": chunk_records,
    }
    return metadata, arrays, episodes, source


def create_split_manifest(episodes, seed):
    keys = sorted(episodes)
    generator = np.random.RandomState(seed)
    generator.shuffle(keys)
    episode_count = len(keys)
    train_count = int(round(0.70 * episode_count))
    val_count = int(round(0.15 * episode_count))
    train_count = min(max(train_count, 1), episode_count - 2)
    val_count = min(max(val_count, 1), episode_count - train_count - 1)
    split_keys = {
        "train": keys[:train_count],
        "validation": keys[train_count : train_count + val_count],
        "test": keys[train_count + val_count :],
    }
    records = []
    for split, selected in split_keys.items():
        for key in selected:
            episode = episodes[key]
            records.append(
                {
                    "env_id": key[0],
                    "episode_id": key[1],
                    "samples": episode["samples"],
                    "partial": episode["partial"],
                    "termination": episode["termination"],
                    "split": split,
                }
            )
    return split_keys, records


def split_keys_from_manifest(records, episodes):
    split_keys = {"train": [], "validation": [], "test": []}
    for record in records:
        key = (int(record["env_id"]), int(record["episode_id"]))
        if key not in episodes:
            raise ValueError(f"Manifest episode missing from dataset: {key}")
        split_keys[record["split"]].append(key)
    if set().union(*[set(values) for values in split_keys.values()]) != set(episodes):
        raise ValueError("Split manifest does not cover every dataset episode exactly once")
    return split_keys


def fit_normalization(features, episodes, train_keys):
    train_indices = np.concatenate([episodes[key]["indices"] for key in train_keys])
    train_values = features[train_indices].astype(np.float64)
    mean = train_values.mean(axis=0)
    std = train_values.std(axis=0)
    std = np.maximum(std, 1e-6)
    return mean.astype(np.float32), std.astype(np.float32)


def coverage_for_keys(targets, episodes, keys):
    indices = np.concatenate([episodes[key]["indices"] for key in keys])
    velocity = targets[indices, :2]
    speed = np.linalg.norm(velocity, axis=1)
    masks = {
        "forward": velocity[:, 0] > MOTION_THRESHOLD_MPS,
        "backward": velocity[:, 0] < -MOTION_THRESHOLD_MPS,
        "left": velocity[:, 1] > MOTION_THRESHOLD_MPS,
        "right": velocity[:, 1] < -MOTION_THRESHOLD_MPS,
        "near_stationary": speed <= MOTION_THRESHOLD_MPS,
    }
    return {
        "samples": int(len(indices)),
        "episodes": int(len(keys)),
        "partial_episodes": int(sum(episodes[key]["partial"] for key in keys)),
        "coverage_threshold_mps": MOTION_THRESHOLD_MPS,
        "actual_motion": {
            name: {"count": int(mask.sum()), "fraction": float(mask.mean())}
            for name, mask in masks.items()
        },
    }


class EpisodeWindowDataset(Dataset):
    def __init__(self, features, targets, episodes, keys, sequence_length):
        self.features = features
        self.targets = targets
        self.episodes = episodes
        self.sequence_length = int(sequence_length)
        self.windows = []
        for key in keys:
            size = episodes[key]["samples"]
            for start in range(0, size, self.sequence_length):
                self.windows.append((key, start, min(self.sequence_length, size - start)))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, item):
        key, start, length = self.windows[item]
        indices = self.episodes[key]["indices"][start : start + length]
        inputs = np.zeros((self.sequence_length, 42), dtype=np.float32)
        targets = np.zeros((self.sequence_length, 2), dtype=np.float32)
        mask = np.zeros(self.sequence_length, dtype=np.float32)
        inputs[:length] = self.features[indices]
        targets[:length] = self.targets[indices, :2]
        mask[:length] = 1.0
        return torch.from_numpy(inputs), torch.from_numpy(targets), torch.from_numpy(mask)


def masked_mse(predictions, targets, mask):
    squared = (predictions - targets).pow(2).sum(dim=-1)
    return (squared * mask).sum() / (mask.sum() * predictions.shape[-1])


def run_epoch(model, loader, device, optimizer=None, gradient_clip=1.0, max_batches=0):
    training = optimizer is not None
    model.train(training)
    squared_error_sum = 0.0
    scalar_count = 0.0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch_index, (inputs, targets, mask) in enumerate(loader):
            if max_batches and batch_index >= max_batches:
                break
            inputs = inputs.to(device)
            targets = targets.to(device)
            mask = mask.to(device)
            if training:
                optimizer.zero_grad()
            predictions, _ = model.forward_sequence(inputs)
            loss = masked_mse(predictions, targets, mask)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
            count = float(mask.sum().item() * targets.shape[-1])
            squared_error_sum += float(loss.item()) * count
            scalar_count += count
    return squared_error_sum / scalar_count


def component_metrics(target, prediction):
    error = prediction - target
    return {
        "count": int(len(target)),
        "vx": {
            "mae_mps": float(np.mean(np.abs(error[:, 0]))),
            "rmse_mps": float(np.sqrt(np.mean(error[:, 0] ** 2))),
            "bias_mps": float(np.mean(error[:, 0])),
        },
        "vy": {
            "mae_mps": float(np.mean(np.abs(error[:, 1]))),
            "rmse_mps": float(np.sqrt(np.mean(error[:, 1] ** 2))),
            "bias_mps": float(np.mean(error[:, 1])),
        },
    }


def lag_analysis(episode_results, component, max_lag_steps=25):
    values = []
    for lag in range(-max_lag_steps, max_lag_steps + 1):
        prediction_parts = []
        target_parts = []
        for result in episode_results:
            prediction = result["prediction"][:, component]
            target = result["target"][:, component]
            if lag > 0:
                prediction, target = prediction[lag:], target[:-lag]
            elif lag < 0:
                prediction, target = prediction[:lag], target[-lag:]
            if len(prediction):
                prediction_parts.append(prediction)
                target_parts.append(target)
        prediction = np.concatenate(prediction_parts)
        target = np.concatenate(target_parts)
        correlation = float(np.corrcoef(prediction, target)[0, 1])
        values.append((lag, correlation))
    best_lag, best_correlation = max(values, key=lambda item: item[1])
    return {"best_lag_steps": best_lag, "best_correlation": best_correlation}


def continuous_episode_inference(
    model, features, targets, episodes, keys, device, warmup_steps, control_dt
):
    model.eval()
    results = []
    max_equivalence_error = 0.0
    with torch.no_grad():
        for key in keys:
            indices = episodes[key]["indices"]
            inputs = torch.from_numpy(features[indices]).to(device)
            target = targets[indices, :2].astype(np.float32)
            hidden = None
            step_predictions = []
            for timestep in range(len(inputs)):
                prediction, hidden = model.step(inputs[timestep : timestep + 1], hidden)
                step_predictions.append(prediction.cpu().numpy()[0])
            step_predictions = np.asarray(step_predictions, dtype=np.float32)
            sequence_predictions, _ = model.forward_sequence(inputs.unsqueeze(0))
            sequence_predictions = sequence_predictions[0].cpu().numpy()
            max_equivalence_error = max(
                max_equivalence_error,
                float(np.max(np.abs(step_predictions - sequence_predictions))),
            )
            results.append(
                {
                    "key": key,
                    "target": target,
                    "prediction": step_predictions,
                    "partial": episodes[key]["partial"],
                    "termination": episodes[key]["termination"],
                }
            )

    target = np.concatenate([result["target"] for result in results])
    prediction = np.concatenate([result["prediction"] for result in results])
    speed = np.linalg.norm(target, axis=1)
    masks = {
        "near_stationary": speed <= MOTION_THRESHOLD_MPS,
        "forward": target[:, 0] > MOTION_THRESHOLD_MPS,
        "backward": target[:, 0] < -MOTION_THRESHOLD_MPS,
        "left": target[:, 1] > MOTION_THRESHOLD_MPS,
        "right": target[:, 1] < -MOTION_THRESHOLD_MPS,
    }
    metrics = {
        "main_includes_episode_startup": True,
        "motion_threshold_mps": MOTION_THRESHOLD_MPS,
        "overall": component_metrics(target, prediction),
        "zero_velocity_baseline": component_metrics(target, np.zeros_like(target)),
        "subsets": {
            name: component_metrics(target[mask], prediction[mask])
            for name, mask in masks.items()
        },
        "step_vs_sequence_max_abs_mps": max_equivalence_error,
    }
    warm_target = []
    warm_prediction = []
    for result in results:
        if len(result["target"]) > warmup_steps:
            warm_target.append(result["target"][warmup_steps:])
            warm_prediction.append(result["prediction"][warmup_steps:])
    if warm_target:
        metrics["post_warmup"] = {
            "warmup_steps": int(warmup_steps),
            **component_metrics(np.concatenate(warm_target), np.concatenate(warm_prediction)),
        }
    for name, component in (("vx", 0), ("vy", 1)):
        analysis = lag_analysis(results, component)
        analysis["best_lag_seconds"] = analysis["best_lag_steps"] * control_dt
        metrics.setdefault("correlation_lag_analysis", {})[name] = analysis
    return metrics, results


def plot_training(history, output_dir):
    figure, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
    axis.plot([row["epoch"] for row in history], [row["train_mse"] for row in history], label="train")
    axis.plot([row["epoch"] for row in history], [row["validation_mse"] for row in history], label="validation")
    axis.set(xlabel="epoch", ylabel="MSE (m/s)^2", title="Velocity-estimator learning curve")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.savefig(output_dir / "loss_curves.png", dpi=150)
    plt.close(figure)


def plot_test_results(results, output_dir, dt):
    selected = sorted(results, key=lambda result: len(result["target"]), reverse=True)[:3]
    figure, axes = plt.subplots(len(selected), 2, figsize=(12, 3.2 * len(selected)), squeeze=False, constrained_layout=True)
    for row, result in enumerate(selected):
        time_axis = np.arange(len(result["target"])) * dt
        for column, name in enumerate(("vx", "vy")):
            axes[row, column].plot(time_axis, result["target"][:, column], label="ground truth", linewidth=1.2)
            axes[row, column].plot(time_axis, result["prediction"][:, column], label="prediction", linewidth=1.0)
            axes[row, column].set(
                title=f"env {result['key'][0]} episode {result['key'][1]}: {name}",
                xlabel="episode time (s)",
                ylabel="m/s",
            )
            axes[row, column].grid(True, alpha=0.25)
            if row == 0:
                axes[row, column].legend()
    figure.savefig(output_dir / "test_episode_traces.png", dpi=150)
    plt.close(figure)

    target = np.concatenate([result["target"] for result in results])
    prediction = np.concatenate([result["prediction"] for result in results])
    error = prediction - target
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for component, name in enumerate(("vx", "vy")):
        axes[component].hist(error[:, component], bins=100, density=True)
        axes[component].axvline(0.0, color="black", linewidth=1)
        axes[component].set(title=f"{name} prediction error", xlabel="prediction - target (m/s)", ylabel="density")
        axes[component].grid(True, alpha=0.2)
    figure.savefig(output_dir / "test_error_distributions.png", dpi=150)
    plt.close(figure)


def save_history(history, output_dir):
    with (output_dir / "loss_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("epoch", "train_mse", "validation_mse", "elapsed_s"))
        writer.writeheader()
        writer.writerows(history)
    plot_training(history, output_dir)


def main():
    args = parse_args()
    dataset_dir = args.dataset.resolve()
    output_dir = args.output_dir.resolve()
    set_reproducibility(args.seed)
    device = resolve_device(args.device)
    print(f"Loading dataset from {dataset_dir}")
    metadata, arrays, episodes, source = load_dataset(dataset_dir)

    manifest_path = output_dir / "split_manifest.json"
    if args.evaluate_only:
        if not output_dir.is_dir():
            raise FileNotFoundError(f"Experiment directory not found: {output_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["source"]["metadata_sha256"] != source["metadata_sha256"]:
            raise ValueError("Dataset metadata hash differs from the experiment manifest")
        split_records = manifest["episodes"]
        split_keys = split_keys_from_manifest(split_records, episodes)
    else:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        split_keys, split_records = create_split_manifest(episodes, args.seed)
        split_summary = {
            split: coverage_for_keys(arrays["velocity_label"], episodes, keys)
            for split, keys in split_keys.items()
        }
        manifest = {
            "seed": args.seed,
            "split_method": "fixed-seed shuffle of whole (env_id, episode_id) groups; approximately 70/15/15 by episode count",
            "source": source,
            "summary": split_summary,
            "episodes": split_records,
        }
        json_dump(manifest_path, manifest)

    if not args.evaluate_only:
        mean, std = fit_normalization(arrays["estimator_input"], episodes, split_keys["train"])
        np.savez(output_dir / "normalization.npz", mean=mean, std=std)
        model = VelocityEstimator(
            input_dim=42,
            hidden_size=args.hidden_size,
            mlp_hidden_size=args.mlp_hidden_size,
            output_dim=2,
            input_mean=torch.from_numpy(mean),
            input_std=torch.from_numpy(std),
        ).to(device)
        train_dataset = EpisodeWindowDataset(
            arrays["estimator_input"], arrays["velocity_label"], episodes,
            split_keys["train"], args.sequence_length,
        )
        validation_dataset = EpisodeWindowDataset(
            arrays["estimator_input"], arrays["velocity_label"], episodes,
            split_keys["validation"], args.sequence_length,
        )
        loader_generator = torch.Generator().manual_seed(args.seed)
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
            generator=loader_generator,
        )
        validation_loader = DataLoader(
            validation_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        max_epochs = 1 if args.smoke_test else args.max_epochs
        max_batches = 2 if args.smoke_test else 0
        best_validation = math.inf
        epochs_without_improvement = 0
        history = []
        training_started = time.time()
        best_path = output_dir / "best_model.pt"
        for epoch in range(1, max_epochs + 1):
            epoch_started = time.time()
            train_mse = run_epoch(
                model, train_loader, device, optimizer, args.gradient_clip, max_batches
            )
            validation_mse = run_epoch(
                model, validation_loader, device, max_batches=max_batches
            )
            elapsed = time.time() - epoch_started
            history.append(
                {"epoch": epoch, "train_mse": train_mse, "validation_mse": validation_mse, "elapsed_s": elapsed}
            )
            print(
                f"epoch {epoch:03d}: train_mse={train_mse:.7f}, "
                f"validation_mse={validation_mse:.7f}, elapsed={elapsed:.2f}s"
            )
            if validation_mse < best_validation - 1e-8:
                best_validation = validation_mse
                epochs_without_improvement = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_config": model.model_config(),
                        "best_epoch": epoch,
                        "best_validation_mse": best_validation,
                        "input_layout": metadata["input_layout"],
                        "target_layout": metadata["label_layout"][:2],
                        "split_manifest": "split_manifest.json",
                    },
                    best_path,
                )
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= args.patience:
                    print(f"Early stopping after {epoch} epochs")
                    break

        save_history(history, output_dir)
        training_config = {
            "architecture": model.model_config(),
            "causal": True,
            "sequence_length": args.sequence_length,
            "window_stride": args.sequence_length,
            "window_hidden_initialization": "zeros independently for every training/validation window",
            "short_sequence_handling": "right padding masked out of MSE",
            "loss": "masked mean squared error on physical full-body vx/vy (m/s)",
            "optimizer": "Adam",
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "gradient_norm_clip": args.gradient_clip,
            "max_epochs": max_epochs,
            "patience": args.patience,
            "seed": args.seed,
            "device": str(device),
            "smoke_test": args.smoke_test,
            "training_elapsed_s": time.time() - training_started,
            "best_validation_mse": best_validation,
            "best_epoch": int(torch.load(best_path, map_location="cpu")["best_epoch"]),
            "dependencies": {
                "python": sys.version,
                "platform": platform.platform(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "matplotlib": matplotlib.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_version": torch.version.cuda,
            },
            "reproducibility_limitations": (
                "Seeds and deterministic cuDNN settings are recorded, but exact bitwise "
                "reproduction can still vary across CUDA, cuDNN, driver, GPU, and PyTorch versions."
            ),
        }
        json_dump(output_dir / "training_config.json", training_config)
        json_dump(
            output_dir / "architecture.json",
            {
                **model.model_config(),
                "layers": [
                    f"GRU(42,{args.hidden_size},1)",
                    f"Linear({args.hidden_size},{args.mlp_hidden_size})",
                    "ELU",
                    f"Linear({args.mlp_hidden_size},2)",
                ],
                "input_layout": metadata["input_layout"],
                "target_layout": metadata["label_layout"][:2],
            },
        )

    best_path = output_dir / "best_model.pt"
    model, checkpoint = load_velocity_estimator(best_path, device)
    evaluation_split = "validation" if args.smoke_test else "test"
    metrics, results = continuous_episode_inference(
        model,
        arrays["estimator_input"],
        arrays["velocity_label"],
        episodes,
        split_keys[evaluation_split],
        device,
        args.warmup_steps,
        float(metadata["control_dt_s"]),
    )
    metrics.update(
        {
            "selected_checkpoint": str(best_path),
            "best_epoch": int(checkpoint["best_epoch"]),
            "best_validation_mse": float(checkpoint["best_validation_mse"]),
            "evaluation_split": evaluation_split,
            "test_was_untouched": evaluation_split != "test" if args.smoke_test else True,
            "evaluated_episodes": len(results),
            "partial_evaluated_episodes": int(sum(result["partial"] for result in results)),
            "evaluated_termination_counts": dict(
                Counter(result["termination"] for result in results)
            ),
        }
    )
    metrics_name = "smoke_validation_metrics.json" if args.smoke_test else "test_metrics.json"
    json_dump(output_dir / metrics_name, metrics)
    plot_test_results(results, output_dir, float(metadata["control_dt_s"]))
    print(json.dumps(metrics, indent=2, sort_keys=True))
    print(f"Experiment complete: {output_dir}")


if __name__ == "__main__":
    main()
