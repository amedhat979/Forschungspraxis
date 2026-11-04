# Standalone GRU velocity estimator

This project baseline predicts full-body-frame `[vx, vy]` in m/s from the synchronized 42-dimensional physical-signal input. It does not use movement commands, simulator velocities, quaternion diagnostics, or any other privileged field as input. It does not modify the locomotion policy, perception pipeline, or rolling-map velocity source, and it is not a claim to reproduce Kim et al.'s exact architecture.

## Architecture and timing

The model in `legged_gym/velocity_estimator.py` is one causal `GRU(42, 64)` layer followed by `Linear(64, 32)`, ELU, and `Linear(32, 2)`. Input normalization is stored as model buffers and is fitted from training rows only.

Training uses non-overlapping 50-step windows (about one second). Every training/validation window starts with a zero GRU hidden state. The final short window of an episode is right-padded and padding is masked out of the MSE. Windows never cross episode or split boundaries. Continuous inference is different: initialize hidden state once at an episode boundary, pass the returned state into every following call, and reset it only at the next boundary. The held-out test evaluation uses this continuous procedure and includes startup samples in its main metrics.

## Reproduce training and evaluation

From `/home/madhout/repos/MGDP/legged_gym`, the completed baseline used:

```bash
python scripts/train_velocity_estimator.py \
  --dataset "$PWD/datasets/velocity_stage1_varied_300s_20261102" \
  --output-dir "$PWD/experiments/velocity_gru_baseline_heldout_20261103" \
  --device cuda:0 \
  --sequence-length 50 \
  --hidden-size 64 \
  --mlp-hidden-size 32 \
  --batch-size 256 \
  --learning-rate 0.001 \
  --gradient-clip 1.0 \
  --max-epochs 100 \
  --patience 10 \
  --seed 20262012
```

Choose a fresh output directory for a new training run. A fast end-to-end check can add `--smoke-test`; smoke mode evaluates the validation split only and does not access test episodes. Re-run continuous evaluation of an existing experiment with:

```bash
python scripts/train_velocity_estimator.py \
  --dataset "$PWD/datasets/velocity_stage1_varied_300s_20261102" \
  --output-dir "$PWD/experiments/velocity_gru_baseline_heldout_20261103" \
  --device cuda:0 \
  --evaluate-only
```

## Stateful checkpoint loading

`step` accepts raw, unnormalized `[batch, 42]` inputs. Normalization is applied inside the loaded model.

```python
import torch
from legged_gym.velocity_estimator import load_velocity_estimator

model, checkpoint = load_velocity_estimator(
    "experiments/velocity_gru_baseline_heldout_20261103/best_model.pt",
    device="cuda:0",
)

hidden = None  # reset at an episode boundary
with torch.no_grad():
    velocity_xy, hidden = model.step(raw_input_batch, hidden)
```

The returned velocity has shape `[batch, 2]`; hidden state has shape `[1, batch, 64]`. Evaluation verified stateful step-by-step predictions against a single full-sequence call within `5.97e-7 m/s` maximum absolute difference.

## Saved artifacts and baseline result

The experiment directory contains the best checkpoint, training-only normalization, architecture/configuration, exact episode split manifest, loss history/curve, held-out metrics, representative traces, and error histograms. The fixed-seed split contains 169,839 training rows in 174 episodes, 35,160 validation rows in 37 episodes, and 35,001 test rows in 37 episodes. Partial episodes are retained and explicitly marked in the manifest. The final test episode set was chosen disjoint from an earlier diagnostic run, and the corrected smoke run used validation only.

The selected epoch was 100 with validation MSE `0.0190369 (m/s)^2`. On continuous episode-held-out test inference, including episode startup:

| target | MAE (m/s) | RMSE (m/s) | signed bias (m/s) | zero-baseline RMSE (m/s) |
|---|---:|---:|---:|---:|
| vx | 0.08724 | 0.14167 | -0.00686 | 0.46151 |
| vy | 0.07748 | 0.12608 | -0.00303 | 0.51405 |

Correlation alignment peaks at zero lag for both components. Traces show some attenuation of sharp peaks but no measured whole-sample delay; correlation lag is only an alignment diagnostic, not proof of physical estimator latency.

This is episode-held-out evaluation from one Go2 asset and the same collection run. Terrain identifiers were not recorded, stationary samples are limited, and it does not demonstrate generalization to unseen terrain, robots, sensor noise, or deployment dynamics.
