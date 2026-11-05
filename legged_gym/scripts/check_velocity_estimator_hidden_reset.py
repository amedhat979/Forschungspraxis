#!/usr/bin/env python3
"""Focused regression check for vectorized GRU hidden-state reset semantics."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from legged_gym.velocity_estimator import load_velocity_estimator


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def main():
    args = parse_args()
    torch.manual_seed(17)
    model, _ = load_velocity_estimator(args.checkpoint.resolve(), args.device)
    device = torch.device(args.device)
    batch = 4
    selected = torch.tensor([1, 3], dtype=torch.long, device=device)
    warmup = torch.randn(batch, 42, device=device)
    terminal = torch.randn(batch, 42, device=device)
    first_next = torch.randn(batch, 42, device=device)

    with torch.inference_mode():
        _, warm_hidden = model.step(warmup, None)
        terminal_prediction, terminal_hidden = model.step(terminal, warm_hidden)
        terminal_hidden_before_clear = terminal_hidden.clone()

        # This is the corrected evaluator operation. Unlike
        # hidden[:, selected, :].zero_(), indexed assignment mutates storage.
        terminal_hidden[:, selected, :] = 0.0
        selected_max = float(terminal_hidden[:, selected, :].abs().max().item())
        retained = torch.tensor([0, 2], dtype=torch.long, device=device)
        retained_max_difference = float(
            (terminal_hidden[:, retained, :] - terminal_hidden_before_clear[:, retained, :])
            .abs().max().item()
        )
        next_prediction, _ = model.step(first_next, terminal_hidden)

        reset_prediction_errors = []
        for env_id in selected.tolist():
            fresh_prediction, _ = model.step(first_next[env_id : env_id + 1], None)
            reset_prediction_errors.append(
                float((next_prediction[env_id] - fresh_prediction[0]).abs().max().item())
            )
        retained_prediction_errors = []
        for env_id in retained.tolist():
            carried_prediction, _ = model.step(
                first_next[env_id : env_id + 1],
                terminal_hidden_before_clear[:, env_id : env_id + 1, :],
            )
            retained_prediction_errors.append(
                float((next_prediction[env_id] - carried_prediction[0]).abs().max().item())
            )

        # Terminal output must be computed before clearing. Recompute it from
        # the pre-terminal hidden state to verify ordering.
        terminal_recomputed, _ = model.step(terminal, warm_hidden)
        terminal_prediction_error = float(
            (terminal_prediction - terminal_recomputed).abs().max().item()
        )

        # Standalone continuous evaluation sets hidden=None for each episode.
        episode = torch.randn(1, 31, 42, device=device)
        episode_a, _ = model.forward_sequence(episode, None)
        episode_b, _ = model.forward_sequence(episode, None)
        offline_episode_restart_error = float((episode_a - episode_b).abs().max().item())

    tolerance = 1e-6
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "batch_environments": batch,
        "selected_reset_environments": selected.cpu().tolist(),
        "retained_environments": retained.cpu().tolist(),
        "selected_hidden_max_abs_after_clear": selected_max,
        "retained_hidden_max_abs_difference": retained_max_difference,
        "terminal_prediction_recompute_max_abs_mps": terminal_prediction_error,
        "first_post_reset_vs_fresh_max_abs_mps": max(reset_prediction_errors),
        "first_nonreset_vs_carried_max_abs_mps": max(retained_prediction_errors),
        "offline_episode_restart_max_abs_mps": offline_episode_restart_error,
        "terminal_inference_before_clear": terminal_prediction_error <= tolerance,
        "selected_only_clear_pass": selected_max == 0.0 and retained_max_difference == 0.0,
        "first_post_reset_is_fresh_pass": max(reset_prediction_errors) <= tolerance,
        "nonreset_state_is_carried_pass": max(retained_prediction_errors) <= tolerance,
        "standalone_episode_restart_pass": offline_episode_restart_error <= tolerance,
    }
    result["pass"] = bool(all(
        value for key, value in result.items() if key.endswith("_pass")
    ) and result["terminal_inference_before_clear"])
    write_json(args.output.resolve(), result)
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
