# Simulator-velocity height-memory diagnostic

`scripts/diagnose_reference_height_memory.py` is an opt-in, read-only diagnostic of the
existing rolling map. It runs the existing policy and perception pipeline with a fixed
command, clears only the map after the policy bootstrap reset, and captures one selected
environment immediately before the map warp, after the warp, and after front-grid fusion.

The saved NPZ contains the 11x11 front validity, 17x11 memory height/confidence/validity,
6x11 below confidence/validity and synchronized simulator terrain truth, simulator body velocity, yaw rate, command, pose, reset
boundaries, and per-update validity gains/losses. Analysis advects valid front-cell centers
using the recorded simulator velocity and the same coordinate transform as the map. A small
set of unit-impulse tags is also warped with the same bilinear rule to show how individual
observations diffuse, are overwritten by later front observations, reach the below crop, or
leave the memory.

Run from `legged_gym` in the active MGDP environment. The output directory must be fresh:

```bash
python scripts/diagnose_reference_height_memory.py \
  --task random_dog_stage1 --algo MGDP \
  --resume_name /home/madhout/repos/MGDP/legged_gym/models/MGDP/stage1/001 \
  --checkpoint_model model_10000.pt \
  --load_world_model_path /home/madhout/repos/MGDP/legged_gym/models/MGDP/stage1/001 \
  --num_envs 2 --sim_device cuda:0 --render_device 0 --graphics_device_num 0 \
  --headless --seed 20261111 \
  --lin_vel_x 0.7 --lin_vel_y 0.0 --heading 0.0 \
  --height_memory_diagnostic_duration 16.0 \
  --height_memory_diagnostic_env_id 0 \
  --height_memory_diagnostic_dir /fresh/output/directory
```

To sweep strict below-crop confidence thresholds against the synchronized simulator
terrain truth, write the derived analysis to another fresh directory:

```bash
python scripts/analyze_height_confidence_tradeoff.py /diagnostic/output/directory \
  --previous-gap-summary /original/diagnostic/analysis_summary.json \
  --original-diagnostic-dir /original/diagnostic \
  --output-dir /fresh/analysis/directory
```

