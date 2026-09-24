import os
import numpy as np

DOG_NAMES = [ "go2"]

os.environ["DOG_NAMES"] = ",".join(DOG_NAMES)

from legged_gym.scripts.play_stage1 import *

CUDA_DEVICE_ID = 0

current_dir = os.getcwd()
parent_dir = os.path.dirname(current_dir)

EXPORT_POLICY = False
RECORD_FRAMES = False
MOVE_CAMERA = True
args = get_args()

args.task = 'random_dog_stage1'
args.num_envs = 2
cuda = f"cuda:{CUDA_DEVICE_ID}"
args.rl_device = cuda
args.render_device = cuda
args.sim_device = cuda
args.graphics_device_num = CUDA_DEVICE_ID
args.checkpoint_model = 'model_10000.pt'
args.load_world_model_policy = True
args.update_wm = False

args.algo = 'MGDP'
real_path = "/models/MGDP/stage1/001"

args.output_name = parent_dir + real_path
args.resume_name = parent_dir + real_path
args.load_world_model_path = parent_dir + real_path

VIS_ENABLE = os.environ.get("MGDP_VIS_ENABLE", "1") != "0"
VIS_INTERVAL = max(1, int(os.environ.get("MGDP_VIS_INTERVAL", "1")))
VIS_SAVE_DIR = os.environ.get("MGDP_VIS_SAVE_DIR", "height_memory_frames")
VIS_MAX_STEPS = max(0, int(os.environ.get("MGDP_VIS_MAX_STEPS", "0")))


def _masked_image(values, valid):
	values = values.detach().cpu().numpy()
	valid = valid.detach().cpu().numpy().astype(bool)
	return np.ma.masked_where(~valid, values)


def _setup_height_memory_figure():
	import matplotlib.pyplot as plt

	figure = plt.figure(figsize=(15, 8), constrained_layout=True)
	return figure


def _grid_extent(x_min, x_max, y_min, y_max, resolution):
	half_cell = 0.5 * resolution
	return [
		y_min - half_cell,
		y_max + half_cell,
		x_min - half_cell,
		x_max + half_cell,
	]


def _draw_height_memory_figure(figure, env, step):
	cfg = env.cfg.height_memory
	front_extent = _grid_extent(
		cfg.front_x_min,
		cfg.front_x_max,
		cfg.y_min,
		cfg.y_max,
		cfg.resolution,
	)
	memory_extent = _grid_extent(
		cfg.x_min,
		cfg.x_max,
		cfg.y_min,
		cfg.y_max,
		cfg.resolution,
	)
	below_x_max = cfg.below_x_min + (
		env.estimated_below_height.shape[1] - 1
	) * cfg.resolution
	below_extent = _grid_extent(
		cfg.below_x_min,
		below_x_max,
		cfg.y_min,
		cfg.y_max,
		cfg.resolution,
	)

	# Clearing the figure also removes the previous colorbar axes. Recreate the
	# six panels on the same Figure so interactive redraws cannot accumulate axes.
	figure.clear()
	axes = figure.subplots(2, 3).ravel()
	env_id = 0
	camera_valid = env.metric_depth_valid[env_id, 0]
	below_valid = env.estimated_below_valid[env_id]
	error = env.estimated_below_height[env_id] - env.true_below_height[env_id]
	error_valid = below_valid & torch.isfinite(error)

	panels = [
		(
			_masked_image(env.metric_depth_raw[env_id, 0], camera_valid),
			"Raw metric depth",
			"viridis",
			None,
			None,
			None,
		),
		(
			_masked_image(
				env.camera_front_height_raw[env_id],
				env.camera_front_height_valid[env_id],
			),
			"Camera front height",
			"terrain",
			-1.0,
			1.0,
			front_extent,
		),
		(
			_masked_image(
				env.height_memory[env_id],
				env.height_memory_confidence[env_id] > 0.5,
			),
			"Rolling memory",
			"terrain",
			-1.0,
			1.0,
			memory_extent,
		),
		(
			env.height_memory_confidence[env_id].detach().cpu().numpy(),
			"Memory confidence",
			"magma",
			0.0,
			1.0,
			memory_extent,
		),
		(
			_masked_image(env.estimated_below_height[env_id], below_valid),
			"Estimated below height",
			"terrain",
			-1.0,
			1.0,
			below_extent,
		),
		(
			_masked_image(error, error_valid),
			"Below-map error",
			"coolwarm",
			None,
			None,
			below_extent,
		),
	]

	for axis, (data, title, cmap, vmin, vmax, extent) in zip(axes, panels):
		if title == "Raw metric depth":
			image = axis.imshow(data, origin="upper", aspect="auto", cmap=cmap)
			axis.set_xlabel("pixel u (column)")
			axis.set_ylabel("pixel v (row)")
		else:
			if title == "Below-map error":
				finite_error = (
					error[error_valid].detach().abs().max().item()
					if bool(error_valid.any().item())
					else 1.0
				)
				limit = max(finite_error, 1e-6)
				vmin, vmax = -limit, limit
			image = axis.imshow(
				data,
				origin="lower",
				aspect="auto",
				extent=extent,
				cmap=cmap,
				vmin=vmin,
				vmax=vmax,
			)
			axis.set_xlabel("y (m)")
			axis.set_ylabel("x (m), forward")
		axis.set_title(title)
		figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

	valid_count = int(error_valid.sum().item())
	if valid_count > 0:
		error_values = error[error_valid]
		mae = error_values.abs().mean().item()
		max_error = error_values.abs().max().item()
		finite_status = bool(torch.isfinite(error_values).all().item())
	else:
		mae = 0.0
		max_error = 0.0
		finite_status = True
	coverage = 100.0 * valid_count / below_valid.numel()
	figure.suptitle(
		f"step={step} | below coverage={coverage:.2f}% | "
		f"MAE={mae:.6f} | max error={max_error:.6f} | "
		f"root z={env.root_states[0, 2].item():.4f} | "
		f"camera fused={env.camera_front_updated_this_step} | finite={finite_status}",
		fontsize=13,
	)
	figure.canvas.draw_idle()


def visualize():
	if not VIS_ENABLE:
		return

	import matplotlib
	if args.headless:
		matplotlib.use("Agg")
	import matplotlib.pyplot as plt

	env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
	env_cfg.env.num_envs = min(getattr(args, "num_envs", 2) or 2, 20)
	env_cfg.camera.load_world_model_policy = True
	env_cfg.camera.update_wm = args.update_wm
	env_cfg.camera.load_world_model_policy_file = args.load_world_model_path
	env_cfg.terrain.num_cols_half = env_cfg.terrain.num_cols
	env_cfg.terrain.border_size = 5
	env_cfg.terrain.max_init_terrain_level = 6
	env_cfg.terrain.num_rows = env_cfg.terrain.max_init_terrain_level + 1
	env_cfg.terrain.num_cols = 3
	env_cfg.terrain.curriculum = True
	env_cfg.noise.add_noise = False
	env_cfg.domain_rand.randomize_friction = False
	env_cfg.domain_rand.push_robots = False
	env_cfg.domain_rand.randomize_base_mass = False
	env_cfg.domain_rand.randomize_limb_mass = False
	env_cfg.commands.ranges.lin_vel_x = [0.7, 0.7]
	env_cfg.commands.ranges.new_lin_vel_x = [0.7, 0.7]
	env_cfg.commands.ranges.lin_vel_y = [0.0, 0.0]
	env_cfg.commands.ranges.ang_vel_yaw = [0.0, 0.0]
	env_cfg.commands.ranges.heading = [0.0, 0.0]

	env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
	obs_dict = env.reset()
	train_cfg.runner.resume = True
	ppo_runner, _ = task_registry.make_alg_runner(
		env=env,
		name=args.task,
		args=args,
		train_cfg=train_cfg,
		log_root=None,
	)
	policy, _ = ppo_runner.get_inference_policy(device=env.device)

	figure = None
	if not args.headless:
		figure = _setup_height_memory_figure()
	else:
		save_dir = VIS_SAVE_DIR or "."
		os.makedirs(save_dir, exist_ok=True)

	try:
		total_steps = VIS_MAX_STEPS or 1000 * int(env.max_episode_length)
		for step in range(total_steps):
			actions = policy(obs_dict)
			obs_dict, _, _, _ = env.step(actions.detach())
			if step % VIS_INTERVAL != 0:
				continue
			if figure is None:
				figure = _setup_height_memory_figure()
			_draw_height_memory_figure(figure, env, step)
			if args.headless:
				figure.savefig(
					os.path.join(save_dir, f"height_memory_{step:06d}.png"),
					dpi=120,
				)
			else:
				plt.pause(0.001)
	finally:
		if figure is not None:
			plt.close(figure)


visualize()
