# Paired rolling height-memory evaluation

`scripts/evaluate_paired_height_memory.py` is an opt-in evaluation path. It leaves the
policy observation and normal reference map active, and creates a separate map whose
only intentional difference is its planar-velocity source. The frozen estimator is not
connected to the policy or installed as the normal rolling-map source.

## Timing and frames

At the end of each completed control interval, after refreshed simulator state and
termination detection but before reset, the evaluator builds the checkpoint's 42 raw
features in this order:

| Slice | Signal | Units |
| --- | --- | --- |
| `0:3` | projected gravity in body coordinates | unitless |
| `3:6` | body-frame angular velocity | rad/s |
| `6:18` | joint position, repository DOF order | rad |
| `18:30` | joint velocity, same DOF order | rad/s |
| `30:42` | clipped action applied during the just-completed interval | policy action units |

This is the same timing and layout used by dataset collection. The loader applies the
training-only normalization stored in the checkpoint. Inference uses `eval()` and
`torch.inference_mode()`. One GRU hidden vector is carried per environment. A terminal
sample is inferred and recorded before reset; only the reset environments' hidden state
and comparison-map state are then cleared before their first post-reset sample.

The predicted `vx, vy` and reference simulator `vx, vy` are both full-body-frame
velocities from the same refreshed state. Each is consumed in the following
`compute_observations()` map update. Both branches use the existing yaw-rate update,
control `dt`, front scan, validity/confidence, interpolation, fusion, and reset logic.
No yaw-aligned conversion or map-frame behavior is changed.

The policy runner performs an internal zero-action reset/bootstrap. The evaluator is
attached after that bootstrap, so it is absent from both the live stream and the saved
rollout, matching collection and offline evaluation.

## Reproduction

Run from `/home/madhout/repos/MGDP/legged_gym` in the active MGDP environment. Every
output directory must be fresh.

Identity check (simulator velocity in both branches, including resets):

```bash
python scripts/evaluate_paired_height_memory.py \
  --task random_dog_stage1 --algo MGDP \
  --resume_name /home/madhout/repos/MGDP/legged_gym/models/MGDP/stage1/001 \
  --checkpoint_model model_10000.pt \
  --load_world_model_path /home/madhout/repos/MGDP/legged_gym/models/MGDP/stage1/001 \
  --num_envs 2 --sim_device cuda:0 --render_device 0 \
  --graphics_device_num 0 --headless --seed 20261103 \
  --paired_height_eval \
  --paired_height_eval_dir /home/madhout/repos/MGDP/legged_gym/experiments/paired_height_identity_reproduction \
  --paired_height_eval_checkpoint /home/madhout/repos/MGDP/legged_gym/experiments/velocity_gru_baseline_heldout_20261103/best_model.pt \
  --paired_height_eval_duration 22.0 \
  --paired_height_eval_source identity \
  --paired_height_eval_command_resampling_time 2.0 \
  --paired_height_eval_stop_probability 0.2 \
  --paired_height_eval_identity_tolerance 1e-6
```

Estimator comparison rollout:

```bash
python scripts/evaluate_paired_height_memory.py \
  --task random_dog_stage1 --algo MGDP \
  --resume_name /home/madhout/repos/MGDP/legged_gym/models/MGDP/stage1/001 \
  --checkpoint_model model_10000.pt \
  --load_world_model_path /home/madhout/repos/MGDP/legged_gym/models/MGDP/stage1/001 \
  --num_envs 4 --sim_device cuda:0 --render_device 0 \
  --graphics_device_num 0 --headless --seed 20261105 \
  --paired_height_eval \
  --paired_height_eval_dir /home/madhout/repos/MGDP/legged_gym/experiments/paired_height_estimator_reproduction \
  --paired_height_eval_checkpoint /home/madhout/repos/MGDP/legged_gym/experiments/velocity_gru_baseline_heldout_20261103/best_model.pt \
  --paired_height_eval_duration 42.0 \
  --paired_height_eval_source estimator \
  --paired_height_eval_command_resampling_time 2.0 \
  --paired_height_eval_stop_probability 0.2 \
  --paired_height_eval_identity_tolerance 1e-6

python scripts/inspect_paired_height_memory.py \
  /home/madhout/repos/MGDP/legged_gym/experiments/paired_height_estimator_reproduction
```

The duration is simulation time per environment. Results include `configuration.json`,
`rollout.npz`, `metrics.json`, representative traces, and typical/high-error snapshots.
The inspector adds `inspection.json` and a movement/map trace plot.

## Valid-cell interpretation

MAE and RMSE are evaluated on the intersection of the two maps' valid cells against the
same simulator terrain samples. Coverage is also reported separately for each branch.
For the current geometry, the 6x11 below crop ends before the front-fusion rows begin,
so every valid cell in that crop is carried history; the explicit carried-history metric
therefore equals the overall below-crop metric. Frames without any common valid cells are
counted and are not assigned an error value.
