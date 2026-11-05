from legged_gym.envs import LeggedRobot
from legged_gym.envs import Legged_terrains
from legged_gym.envs import Legged_rewards
from legged_gym.envs import Legged_camera, CameraMixin
from .random_dog_config_stage1 import RandomCfgStage1, RandomCfgPPOStage1
import cv2, os
import torch
import warp as wp
from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil
import random
from termcolor import cprint
import torch.nn as nn
import torch.nn.functional as F


@wp.kernel
def _max_surface_z_per_cell(
    base_points: wp.array(dtype=wp.vec3, ndim=2),  # type: ignore
    points_valid: wp.array(dtype=wp.int32, ndim=2),  # type: ignore
    local_cell_indices: wp.array(dtype=wp.int32, ndim=2),  # type: ignore
    surface_z: wp.array(dtype=wp.float32, ndim=1),  # type: ignore
    cell_count: wp.array(dtype=wp.int32, ndim=1),  # type: ignore
    grid_cell_count: int,
):
    env_id, point_id = wp.tid()
    if points_valid[env_id, point_id] != 0:
        global_cell = env_id * grid_cell_count + local_cell_indices[env_id, point_id]
        wp.atomic_max(surface_z, global_cell, base_points[env_id, point_id][2])
        wp.atomic_add(cell_count, global_cell, 1)


class Randomdog(CameraMixin, Legged_terrains, Legged_camera, Legged_rewards, LeggedRobot):
    cfg: RandomCfgStage1

    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        self.global_counter = 0
        self.metric_depth_update_counter = 0
        self.camera_front_updated_this_step = False
        self._camera_ray_cache = {}
        self.use_world_model = self.cfg.camera.world_model
        self.use_memory = self.cfg.camera.use_memory
        self.use_map_decoder = self.cfg.camera.use_map_decoder
        self.load_world_model_policy = self.cfg.camera.load_world_model_policy
        self.noise_gaussian = self.cfg.camera.noise_gaussian
        self.noise_dropout = self.cfg.camera.noise_dropout
        self.normalize = self.cfg.camera.normalize

        self.terrain_adaptive_reward = getattr(self.cfg.rewards, 'terrain_adaptive_reward', True)

        if self.use_world_model:
            from .utils.net_work import ImageEncoder, Memory, ImageDecoder, MapEncoder, MapDecoder

            EncoderCfg = getattr(self.cfg, 'encoder_ppo_ref', None) or RandomCfgPPOStage1
            CNNModule_info = EncoderCfg.Encoder.CNNModule_info
            self.cnn_encoder = ImageEncoder(
                input_channels=CNNModule_info["input_channels"],
                hidden_channels=CNNModule_info["hidden_channels"],
                output_channels=CNNModule_info["output_channels"],
                pool=CNNModule_info["pool"]
            ).to(self.device)

            decoder_hidden_ch = CNNModule_info["hidden_channels"][::-1]
            self.cnn_decoder = ImageDecoder(
                input_dims=CNNModule_info["output_channels"],
                hidden_channels=decoder_hidden_ch,
                pool=CNNModule_info["pool"]
            ).to(self.device)

            if self.use_map_decoder:
                MapModule_info = EncoderCfg.Encoder.MapModule_info
                self.map_encoder = MapEncoder(
                    input_channels=MapModule_info["input_channels"],
                    hidden_channels=MapModule_info["hidden_channels"],
                    output_channels=MapModule_info["output_channels"],
                    pool=MapModule_info["pool"]
                ).to(self.device)

                self.map_decoder = MapDecoder(
                    input_dims=MapModule_info["output_channels"],
                    hidden_channels=MapModule_info["hidden_channels"][::-1],
                    pool=MapModule_info["pool"]
                ).to(self.device)

            if self.use_memory:
                GRUModule_info = EncoderCfg.Encoder.GRUModule_info
                self.hidden_states = None
                self.memory_lstm = Memory(GRUModule_info["input_dims"],
                                          GRUModule_info["rnn_type"],
                                          GRUModule_info["rnn_num_layers"],
                                          GRUModule_info["rnn_hidden_dims"]).to(self.device)

            self.temperature = 0.1
            self.info_nce_loss = nn.CrossEntropyLoss()
            self.mse_loss = nn.MSELoss()
            self.l1_loss = nn.L1Loss()

            if self.load_world_model_policy:
                from legged_gym import LEGGED_GYM_ROOT_DIR
                wm_file = 'wm_best.pt' if (getattr(self.cfg.camera, 'update_wm', True) is False) else 'wm_best.pt'
                world_model_path = self.cfg.camera.load_world_model_policy_file.format(
                    LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR) + "/stage1_nn/" + wm_file
                cprint(f"load world model path: {world_model_path}", 'yellow', attrs=['bold'])

                world_model_dict = torch.load(world_model_path, map_location=self.device)
                self.cnn_encoder.load_state_dict(world_model_dict['image_encoder'])
                self.cnn_decoder.load_state_dict(world_model_dict['image_decoder'])
                if self.use_map_decoder:
                    if 'map_encoder' in world_model_dict and 'map_decoder' in world_model_dict:
                        self.map_encoder.load_state_dict(world_model_dict['map_encoder'])
                        self.map_decoder.load_state_dict(world_model_dict['map_decoder'])
                        cprint("World model: map_encoder/map_decoder loaded from checkpoint", 'green')
                    else:
                        cprint("World model: map_encoder/map_decoder NOT in checkpoint -> prediction may be constant (random init)", 'red', attrs=['bold'])
                if self.use_memory and 'memory_encoder' in world_model_dict:
                    self.memory_lstm.load_state_dict(world_model_dict['memory_encoder'])

                self.set_wm_mode(
                    update_wm=self.cfg.camera.update_wm,
                    world_model_dict=world_model_dict
                )
            else:
                self.set_wm_mode(
                    update_wm=self.cfg.camera.update_wm,
                )



        if self.use_camera:
            if self.image_nums is None:
                self.image_buf = torch.zeros(
                    self.num_envs,
                    1,
                    self.resized[0],  # rows = height
                    self.resized[1],  # cols = width
                    device=self.device,
                    dtype=torch.float,
                )

                self.image_clean_buf = torch.zeros(
                    self.num_envs,
                    1,
                    self.resized[0],  # rows = height
                    self.resized[1],  # cols = width
                    device=self.device,
                    dtype=torch.float,
                )
            else:
                self.image_buf = torch.zeros(
                    self.num_envs,
                    self.image_nums,
                    self.resized[0],  # rows = height
                    self.resized[1],  # cols = width
                    device=self.device,
                    dtype=torch.float,
                )
            self.image_clean_buf = torch.zeros(
                self.num_envs,
                self.image_nums,
                self.resized[0],  # rows = height
                self.resized[1],  # cols = width
                device=self.device,
                dtype=torch.float,
            )
        else:
            self.image_buf = None

        if (self.use_camera or self.use_lidar) and self.cfg.camera.camera_type == 'warp':
            from warp_sensor import WarpManager, Config as WarpConfig
            from .utils.sensor_config import Camera, Lidar, ImageProcess
            cfg = WarpConfig()
            if self.cfg.camera.use_camera == True:
                cfg.camera.pattern = Camera.pattern
                cfg.camera.offset = Camera.offset
                cfg.camera.process = Camera.process
                print('camera_config', Camera())
            if self.cfg.camera.use_lidar == True:
                cfg.lidar.pattern = Lidar().pattern
                print('lidar_config', Lidar().pattern)
            else:
                cfg.lidar = None

            print()
            self.terrain.vertices -= np.array([self.terrain.cfg.border_size, self.terrain.cfg.border_size, 0])
            self.warp_manager = WarpManager(self.num_envs, self, cfg=cfg, device=self.device)



    def set_wm_mode(self, update_wm, world_model_dict=None):
        """
        Set train/eval and gradient flags for world model. Restore optimizer state from world_model_dict if given.
        """
        self._update_wm = update_wm
        self.cnn_encoder.train(update_wm)
        self.cnn_decoder.train(update_wm)

        if self.use_map_decoder:
            self.map_encoder.train(update_wm)
            self.map_decoder.train(update_wm)

        if self.use_memory:
            self.memory_lstm.train(update_wm)

        for param in self.cnn_encoder.parameters():
            param.requires_grad = update_wm
        for param in self.cnn_decoder.parameters():
            param.requires_grad = update_wm

        if self.use_map_decoder:
            for param in self.map_encoder.parameters():
                param.requires_grad = update_wm
            for param in self.map_decoder.parameters():
                param.requires_grad = update_wm

        if self.use_memory:
            for param in self.memory_lstm.parameters():
                param.requires_grad = update_wm


        params_encoder = list(self.cnn_encoder.parameters())
        if self.use_map_decoder:
            params_encoder += list(self.map_encoder.parameters())
        if self.use_memory:
            params_encoder += list(self.memory_lstm.parameters())
        params_decoder = list(self.cnn_decoder.parameters())
        if self.use_map_decoder:
            params_decoder += list(self.map_decoder.parameters())

        wm_lr = getattr(self.cfg.camera, 'wm_lr', 1e-4)
        wm_decoder_lr_scale = getattr(self.cfg.camera, 'wm_decoder_lr_scale', 1.0)
        wm_weight_decay = getattr(self.cfg.camera, 'wm_weight_decay', 0.0)
        params = [
            {'params': params_encoder, 'lr': wm_lr, 'weight_decay': 0.0},
            {'params': params_decoder, 'lr': wm_lr * wm_decoder_lr_scale, 'weight_decay': wm_weight_decay},
        ]

        self.wm_optimizer = torch.optim.Adam(params)
        if update_wm:
            if world_model_dict is not None and 'wm_optimizer' in world_model_dict:
                self.wm_optimizer.load_state_dict(world_model_dict['wm_optimizer'])
                cprint("World model set to TRAIN (from resume) mode", 'green')
            else:
                cprint("World model set to TRAIN (from scratch) mode", 'green')
        else:
            if world_model_dict is not None and 'wm_optimizer' in world_model_dict:
                self.wm_optimizer.load_state_dict(world_model_dict['wm_optimizer'])
            cprint("World model set to EVAL mode (frozen)", 'green')

    def _backproject_metric_depth_to_camera_points(self, metric_depth, depth_valid):
        camera_pattern = self.warp_manager['camera'].cfg.pattern
        raw_height = camera_pattern.height
        raw_width = camera_pattern.width
        cache_key = (
            raw_height,
            raw_width,
            camera_pattern.horizontal_fov_deg,
            metric_depth.device,
            metric_depth.dtype,
        )

        if cache_key not in self._camera_ray_cache:
            cx = raw_width / 2.0
            cy = raw_height / 2.0
            horizontal_fov = torch.tensor(
                camera_pattern.horizontal_fov_deg,
                device=metric_depth.device,
                dtype=metric_depth.dtype,
            ) * (torch.pi / 180.0)
            focal_length = (raw_width / 2.0) / torch.tan(horizontal_fov / 2.0)
            pixel_u = torch.arange(raw_width, device=metric_depth.device, dtype=metric_depth.dtype)
            pixel_v = torch.arange(raw_height, device=metric_depth.device, dtype=metric_depth.dtype)
            pixel_v, pixel_u = torch.meshgrid(pixel_v, pixel_u, indexing='ij')
            camera_rays = torch.stack(
                ((pixel_u - cx) / focal_length,
                 (pixel_v - cy) / focal_length,
                 torch.ones_like(pixel_u)),
                dim=-1,
            ).reshape(-1, 3)
            self._camera_ray_cache[cache_key] = camera_rays

        camera_rays = self._camera_ray_cache[cache_key]
        metric_depth_flat = metric_depth[:, 0].reshape(self.num_envs, -1, 1)
        depth_valid_flat = depth_valid[:, 0].reshape(self.num_envs, -1)
        camera_points = metric_depth_flat * camera_rays.unsqueeze(0)
        camera_points.masked_fill_(~depth_valid_flat.unsqueeze(-1), 0.0)

        return camera_points, depth_valid_flat

    def _transform_camera_points_to_base(self, camera_points, points_valid):
        camera_data = self.warp_manager['camera']
        num_points = camera_points.shape[1]
        camera_rotation = camera_data.offset_q
        camera_translation = camera_data.offset_p

        expanded_rotation = camera_rotation.unsqueeze(1).expand(
            -1, num_points, -1
        ).reshape(-1, 4)
        rotated_points = quat_rotate(
            expanded_rotation,
            camera_points.reshape(-1, 3),
        ).reshape(self.num_envs, num_points, 3)
        base_points = rotated_points + camera_translation.unsqueeze(1)
        base_points.masked_fill_(~points_valid.unsqueeze(-1), 0.0)

        return base_points, points_valid

    def _transform_base_points_to_height_frame(self, base_points, points_valid):
        num_points = base_points.shape[1]
        base_quat = self.base_quat
        yaw_quat = base_quat.clone()
        yaw_quat[:, :2] = 0.0
        yaw_quat = normalize(yaw_quat)

        expanded_base_quat = base_quat.unsqueeze(1).expand(
            -1, num_points, -1
        ).reshape(-1, 4)
        expanded_yaw_quat = yaw_quat.unsqueeze(1).expand(
            -1, num_points, -1
        ).reshape(-1, 4)
        points_world_relative = quat_rotate(
            expanded_base_quat,
            base_points.reshape(-1, 3),
        )
        points_height_frame = quat_rotate_inverse(
            expanded_yaw_quat,
            points_world_relative,
        ).reshape(self.num_envs, num_points, 3)
        points_height_frame.masked_fill_(~points_valid.unsqueeze(-1), 0.0)

        return points_height_frame, points_valid

    def _rasterize_camera_front_height_grid(self, base_points, points_valid):
        cfg = self.cfg.height_memory
        resolution = cfg.resolution
        front_x_min = cfg.front_x_min
        front_x_max = cfg.front_x_max
        y_min = cfg.y_min
        y_max = cfg.y_max
        grid_rows = int(round((front_x_max - front_x_min) / resolution)) + 1
        grid_cols = int(round((y_max - y_min) / resolution)) + 1

        x_base = base_points[:, :, 0]
        y_base = base_points[:, :, 1]
        z_base = base_points[:, :, 2]
        inside = (
            points_valid
            & (x_base >= front_x_min - 0.5 * resolution)
            & (x_base < front_x_max + 0.5 * resolution)
            & (y_base >= y_min - 0.5 * resolution)
            & (y_base < y_max + 0.5 * resolution)
        )

        row_index = torch.floor(
            (x_base - front_x_min + 0.5 * resolution) / resolution
        ).long()
        col_index = torch.floor(
            (y_base - y_min + 0.5 * resolution) / resolution
        ).long()
        inside &= (
            (row_index >= 0) & (row_index < grid_rows)
            & (col_index >= 0) & (col_index < grid_cols)
        )

        cell_index = row_index * grid_cols + col_index
        cell_index = torch.where(inside, cell_index, torch.zeros_like(cell_index))
        surface_z = torch.full(
            (self.num_envs * grid_rows * grid_cols,),
            -torch.inf,
            device=base_points.device,
            dtype=base_points.dtype,
        )
        cell_count = torch.zeros(
            self.num_envs * grid_rows * grid_cols,
            device=base_points.device,
            dtype=torch.int32,
        )
        warp_base_points = wp.from_torch(
            base_points.contiguous(),
            dtype=wp.vec3,
        )
        warp_points_valid = wp.from_torch(
            inside.to(dtype=torch.int32).contiguous(),
            dtype=wp.int32,
        )
        warp_cell_indices = wp.from_torch(
            cell_index.to(dtype=torch.int32).contiguous(),
            dtype=wp.int32,
        )
        warp_surface_z = wp.from_torch(surface_z, dtype=wp.float32)
        warp_cell_count = wp.from_torch(cell_count, dtype=wp.int32)
        wp.launch(
            kernel=_max_surface_z_per_cell,
            dim=(self.num_envs, base_points.shape[1]),
            inputs=[
                warp_base_points,
                warp_points_valid,
                warp_cell_indices,
                warp_surface_z,
                warp_cell_count,
                grid_rows * grid_cols,
            ],
            device=base_points.device,
            stream=wp.stream_from_torch(torch.cuda.current_stream(device=base_points.device)),
        )

        grid_valid = cell_count > 0
        surface_z = surface_z.masked_fill(~grid_valid, 0.0)

        grid_height = torch.clamp(
            -surface_z,
            -1.0,
            1.0,
        )
        grid_height = grid_height.masked_fill(~grid_valid, 0.0)

        return (
            grid_height.reshape(self.num_envs, grid_rows, grid_cols),
            grid_valid.reshape(self.num_envs, grid_rows, grid_cols),
            inside,
        )

    def get_camera_sensor(self):
        if self.cfg.camera.camera_type == 'isaac':
            self.gym.fetch_results(self.sim, True)
            self.gym.step_graphics(self.sim)
            self.gym.render_all_camera_sensors(self.sim)
            self.gym.start_access_image_tensors(self.sim)
            cur_images = self.process_depth_image()
        elif self.cfg.camera.camera_type == 'warp':
            self.warp_manager.warp_update_frame()
            camera_data = self.warp_manager['camera']
            raw_camera_tensor = camera_data.tensor
            self.metric_depth_raw = raw_camera_tensor.clone().reshape(
                self.num_envs,
                1,
                raw_camera_tensor.shape[-2],
                raw_camera_tensor.shape[-1],
            )

            camera_pattern = camera_data.cfg.pattern
            self.metric_depth_valid = (
                torch.isfinite(self.metric_depth_raw)
                & (self.metric_depth_raw >= camera_pattern.min_range)
                & (self.metric_depth_raw <= camera_pattern.max_range)
                & (self.metric_depth_raw != 1000.0)
            )
            self.camera_points_raw, self.camera_points_valid = (
                self._backproject_metric_depth_to_camera_points(
                    self.metric_depth_raw,
                    self.metric_depth_valid,
                )
            )
            self.camera_points_base, self.camera_points_base_valid = (
                self._transform_camera_points_to_base(
                    self.camera_points_raw,
                    self.camera_points_valid,
                )
            )
            self.camera_points_height_frame, self.camera_points_height_frame_valid = (
                self._transform_base_points_to_height_frame(
                    self.camera_points_base,
                    self.camera_points_base_valid,
                )
            )
            (
                self.camera_front_height_raw,
                self.camera_front_height_valid,
                front_points_inside,
            ) = self._rasterize_camera_front_height_grid(
                self.camera_points_height_frame,
                self.camera_points_height_frame_valid,
            )
            self.current_front_scan = self.camera_front_height_raw
            self.camera_front_updated_this_step = True
            true_clearance = torch.clamp(
                self.root_states[:, 2].unsqueeze(1) - self.measured_heights,
                -1.0,
                1.0,
            )
            num_map_rows = self.cfg.terrain.num_point_x
            num_map_cols = self.cfg.terrain.num_point_y
            front_row_start = self._hm_x_index(self.cfg.height_memory.front_x_min)
            self.true_front_height = true_clearance.reshape(
                self.num_envs,
                num_map_rows,
                num_map_cols,
            )[:, front_row_start:front_row_start + self.camera_front_height_raw.shape[1], :]

            self.metric_depth_update_counter += 1
            if self.metric_depth_update_counter % 100 == 0:
                env_raw_depth = self.metric_depth_raw[0]
                env_valid = self.metric_depth_valid[0]
                valid_depths = env_raw_depth[env_valid]
                valid_count = int(env_valid.sum().item())
                invalid_count = int(env_valid.numel() - valid_count)
                if valid_count > 0:
                    min_valid_depth = valid_depths.min().item()
                    max_valid_depth = valid_depths.max().item()
                    print(
                        f"[Warp metric depth] update={self.metric_depth_update_counter}, "
                        f"shape={tuple(self.metric_depth_raw.shape)}, "
                        f"min_valid={min_valid_depth:.6f}, "
                        f"max_valid={max_valid_depth:.6f}, "
                        f"valid={valid_count}, invalid={invalid_count}",
                        flush=True,
                    )
                else:
                    print(
                        f"[Warp metric depth] update={self.metric_depth_update_counter}, "
                        f"shape={tuple(self.metric_depth_raw.shape)}, "
                        f"min_valid=none, max_valid=none, "
                        f"valid=0, invalid={invalid_count}",
                        flush=True,
                    )
                env_points = self.camera_points_raw[0]
                env_points_valid = self.camera_points_valid[0]
                valid_points = env_points[env_points_valid]
                valid_point_count = int(env_points_valid.sum().item())
                all_finite = bool(torch.isfinite(valid_points).all().item())
                if valid_point_count > 0:
                    valid_z = valid_points[:, 2]
                    z_error = (valid_z - env_raw_depth[env_valid]).abs().max().item()
                    min_valid_z = valid_z.min().item()
                    max_valid_z = valid_z.max().item()
                    print(
                        f"[Warp camera points] shape={tuple(self.camera_points_raw.shape)}, "
                        f"valid={valid_point_count}, min_z={min_valid_z:.6f}, "
                        f"max_z={max_valid_z:.6f}, max_z_error={z_error:.6e}, "
                        f"all_finite={all_finite}",
                        flush=True,
                    )
                else:
                    print(
                        f"[Warp camera points] shape={tuple(self.camera_points_raw.shape)}, "
                        f"valid=0, min_z=none, max_z=none, "
                        f"max_z_error=none, all_finite={all_finite}",
                        flush=True,
                    )
                base_points = self.camera_points_base[0]
                base_points_valid = self.camera_points_base_valid[0]
                valid_base_points = base_points[base_points_valid]
                base_valid_count = int(base_points_valid.sum().item())
                base_all_finite = bool(torch.isfinite(valid_base_points).all().item())
                if base_valid_count > 0:
                    min_base = valid_base_points.min(dim=0).values
                    max_base = valid_base_points.max(dim=0).values
                    forward_fraction = (valid_base_points[:, 0] > 0).float().mean().item()
                    print(
                        f"[Warp base points] shape={tuple(self.camera_points_base.shape)}, "
                        f"valid={base_valid_count}, "
                        f"x=[{min_base[0].item():.6f}, {max_base[0].item():.6f}], "
                        f"y=[{min_base[1].item():.6f}, {max_base[1].item():.6f}], "
                        f"z=[{min_base[2].item():.6f}, {max_base[2].item():.6f}], "
                        f"all_finite={base_all_finite}, "
                        f"x_positive_fraction={forward_fraction:.6f}, "
                        f"camera_translation={camera_data.offset_p[0].tolist()}, "
                        f"camera_quaternion={camera_data.offset_q[0].tolist()}",
                        flush=True,
                    )
                else:
                    print(
                        f"[Warp base points] shape={tuple(self.camera_points_base.shape)}, "
                        f"valid=0, x=none, y=none, z=none, "
                        f"all_finite={base_all_finite}, x_positive_fraction=none, "
                        f"camera_translation={camera_data.offset_p[0].tolist()}, "
                        f"camera_quaternion={camera_data.offset_q[0].tolist()}",
                        flush=True,
                    )
                height_points = self.camera_points_height_frame[0]
                height_points_valid = self.camera_points_height_frame_valid[0]
                valid_height_points = height_points[height_points_valid]
                height_valid_count = int(height_points_valid.sum().item())
                height_all_finite = bool(torch.isfinite(valid_height_points).all().item())
                if height_valid_count > 0:
                    min_height_points = valid_height_points.min(dim=0).values
                    max_height_points = valid_height_points.max(dim=0).values
                    print(
                        f"[Warp height frame] shape={tuple(self.camera_points_height_frame.shape)}, "
                        f"valid={height_valid_count}, "
                        f"x=[{min_height_points[0].item():.6f}, {max_height_points[0].item():.6f}], "
                        f"y=[{min_height_points[1].item():.6f}, {max_height_points[1].item():.6f}], "
                        f"z=[{min_height_points[2].item():.6f}, {max_height_points[2].item():.6f}], "
                        f"all_finite={height_all_finite}, "
                        f"roll={self.roll[0].item():.6f}, "
                        f"pitch={self.pitch[0].item():.6f}, "
                        f"yaw={self.yaw[0].item():.6f}",
                        flush=True,
                    )
                else:
                    print(
                        f"[Warp height frame] shape={tuple(self.camera_points_height_frame.shape)}, "
                        f"valid=0, x=none, y=none, z=none, "
                        f"all_finite={height_all_finite}, "
                        f"roll={self.roll[0].item():.6f}, "
                        f"pitch={self.pitch[0].item():.6f}, "
                        f"yaw={self.yaw[0].item():.6f}",
                        flush=True,
                    )
                env_front_grid = self.camera_front_height_raw[0]
                env_front_valid = self.camera_front_height_valid[0]
                valid_front_heights = env_front_grid[env_front_valid]
                front_valid_count = int(env_front_valid.sum().item())
                inside_count = int(front_points_inside[0].sum().item())
                front_all_finite = bool(torch.isfinite(valid_front_heights).all().item())
                if front_valid_count > 0:
                    print(
                        f"[Warp front height] shape={tuple(self.camera_front_height_raw.shape)}, "
                        f"points_inside={inside_count}, cells={front_valid_count}/121, "
                        f"coverage={100.0 * front_valid_count / 121.0:.2f}%, "
                        f"min={valid_front_heights.min().item():.6f}, "
                        f"max={valid_front_heights.max().item():.6f}, "
                        f"all_finite={front_all_finite}",
                        flush=True,
                    )
                    privileged_front = self.true_front_height[0]
                    mutually_valid = env_front_valid
                    camera_values = env_front_grid[mutually_valid]
                    privileged_values = privileged_front[mutually_valid]
                    signed_error = camera_values - privileged_values
                    error_mean = signed_error.mean()
                    residual_error = signed_error - error_mean
                    front_row_start = self._hm_x_index(self.cfg.height_memory.front_x_min)
                    print(
                        f"[Camera front vs true] camera_shape={tuple(env_front_grid.shape)}, "
                        f"privileged_shape={tuple(privileged_front.shape)}, "
                        f"same_env=0, same_current_step=True, "
                        f"mutually_valid_cells={signed_error.numel()}, "
                        f"camera_mean={camera_values.mean().item():.6f}, "
                        f"camera_min={camera_values.min().item():.6f}, "
                        f"camera_max={camera_values.max().item():.6f}, "
                        f"privileged_mean={privileged_values.mean().item():.6f}, "
                        f"privileged_min={privileged_values.min().item():.6f}, "
                        f"privileged_max={privileged_values.max().item():.6f}, "
                        f"signed_mean={error_mean.item():.6f}, "
                        f"signed_median={signed_error.median().item():.6f}, "
                        f"signed_std={signed_error.std(unbiased=False).item():.6f}, "
                        f"signed_min={signed_error.min().item():.6f}, "
                        f"signed_max={signed_error.max().item():.6f}, "
                        f"mae={signed_error.abs().mean().item():.6f}, "
                        f"rmse={torch.sqrt(torch.mean(signed_error ** 2)).item():.6f}, "
                        f"bias_removed_mae={residual_error.abs().mean().item():.6f}, "
                        f"bias_removed_max_abs={residual_error.abs().max().item():.6f}",
                        flush=True,
                    )
                else:
                    print(
                        f"[Warp front height] shape={tuple(self.camera_front_height_raw.shape)}, "
                        f"points_inside={inside_count}, cells=0/121, coverage=0.00%, "
                        f"min=none, max=none, all_finite={front_all_finite}",
                        flush=True,
                    )
            if self.cfg.camera.use_camera == True:
                cur_images = self.warp_manager['camera'].data.squeeze()

            if self.cfg.camera.use_lidar == True:
                self.cur_lidar = self.warp_manager['lidar'].data.squeeze()
                # print('cur_images',  self.cur_lidar.shape)

            noisy_cur_images = cur_images.clone()
            if self.noise_gaussian is not None:
                noisy_cur_images.add_(torch.randn_like(noisy_cur_images) * self.noise_gaussian)
            if self.noise_dropout is not None:
                mask = torch.rand_like(noisy_cur_images) > self.noise_dropout
                noisy_cur_images.mul_(mask)


            if self.normalize:
                near = float(self.cfg.camera.near_clip)
                far = float(self.cfg.camera.far_clip)
                depth_range = far - near
                if depth_range < 1e-6:
                    depth_range = 1e-6
                cur_images = ((cur_images.clamp(near, far) - near) / depth_range).clamp(0.0, 1.0)
                noisy_cur_images = ((noisy_cur_images.clamp(near, far) - near) / depth_range).clamp(0.0, 1.0)

            if self.image_nums:
                self.image_clean_buf = torch.cat([
                    self.image_clean_buf[:, 1:, :, :],
                    cur_images.unsqueeze(1)
                ], dim=1)

                self.image_buf = torch.cat([
                    self.image_buf[:, 1:, :, :],
                    noisy_cur_images.unsqueeze(1)
                ], dim=1)

            else:
                self.image_clean_buf = cur_images
                self.image_buf = noisy_cur_images

        if self.image_nums == 1 or self.image_nums == None:
            pass
        else:
            at_reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
            if len(at_reset_env_ids) > 0:
                self.image_buf[at_reset_env_ids, 0, :, :] = noisy_cur_images[at_reset_env_ids, :, :]
                self.image_buf[at_reset_env_ids, 1, :, :] = noisy_cur_images[at_reset_env_ids, :, :]

                self.image_clean_buf[at_reset_env_ids, 0, :, :] = cur_images[at_reset_env_ids, :, :]
                self.image_clean_buf[at_reset_env_ids, 1, :, :] = cur_images[at_reset_env_ids, :, :]

        if self.cfg.camera.camera_type == 'isaac':
            self.gym.end_access_image_tensors(self.sim)

        if self.use_world_model:
            self.visual_l1_loss = 0
            self.visual_mse_loss = 0

            self.height_map_bce_loss = 0
            self.contrastive_loss = 0

            visual_input = self.image_buf.to(self.device)
            batch_size = visual_input.size(0)

            if not getattr(self, '_update_wm', self.cfg.camera.update_wm):
                with torch.no_grad():
                    visual_pre, obs_height_pre, obs_height_input, visual_token, self.visual_mse_loss, self.visual_l1_loss, \
                        self.height_mse_loss, self.height_l1_loss, self.contrastive_loss, \
                        self.height_visual_mse_loss = self.compute_world_model_outputs(
                        visual_input, batch_size, update_wm=False
                    )

                    self.total_wm_loss = (1.0 * self.visual_mse_loss + 0.0 * self.visual_l1_loss +
                                          1.0 * self.height_mse_loss + 0.0 * self.height_l1_loss +
                                          0.0 * self.height_visual_mse_loss +
                                          0.0 * self.contrastive_loss)
            else:
                visual_input = self.image_buf.to(self.device).clone().detach().requires_grad_(True)
                (visual_pre, obs_height_pre, obs_height_input, visual_token, self.visual_mse_loss,
                 self.visual_l1_loss, \
                    self.height_mse_loss, self.height_l1_loss, self.contrastive_loss, \
                    self.height_visual_mse_loss) = self.compute_world_model_outputs(
                    visual_input, batch_size, update_wm=True
                )

                w_v_mse = getattr(self.cfg.camera, 'wm_visual_mse_weight', 0.7)
                w_v_l1 = getattr(self.cfg.camera, 'wm_visual_l1_weight', 0.3)
                w_h_mse = getattr(self.cfg.camera, 'wm_height_mse_weight', 1.0)
                w_h_l1 = getattr(self.cfg.camera, 'wm_height_l1_weight', 0.2)
                w_hv = getattr(self.cfg.camera, 'wm_height_visual_mse_weight', 0.7)
                w_cont = getattr(self.cfg.camera, 'wm_contrastive_weight', 0.3)
                self.total_wm_loss = (w_v_mse * self.visual_mse_loss + w_v_l1 * self.visual_l1_loss +
                                      w_h_mse * self.height_mse_loss + w_h_l1 * self.height_l1_loss +
                                      w_hv * self.height_visual_mse_loss + w_cont * self.contrastive_loss)
                self.total_wm_loss.requires_grad_(True)

                self.wm_optimizer.zero_grad()
                self.total_wm_loss.backward()
                wm_grad_clip = getattr(self.cfg.camera, 'wm_grad_clip', None)
                if wm_grad_clip is not None and wm_grad_clip > 0:
                    all_wm_params = []
                    for g in self.wm_optimizer.param_groups:
                        all_wm_params += g['params']
                    torch.nn.utils.clip_grad_norm_(all_wm_params, max_norm=float(wm_grad_clip))
                self.wm_optimizer.step()
            if self.cfg.camera.render_compare_pre_map and self.use_map_decoder and obs_height_pre is not None:
                pred_height = obs_height_pre[0, 0].detach().cpu().numpy()
                true_height = obs_height_input[0, 0].detach().cpu().numpy()
                if getattr(self.cfg.camera, 'debug_height_stats', False) and self.global_counter % 200 == 0:
                    pred_t = obs_height_pre[0, 0].detach()
                    true_t = obs_height_input[0, 0].detach()
                    cprint(f"[WM height] step={self.global_counter} pred: min={pred_t.min().item():.4f} max={pred_t.max().item():.4f} mean={pred_t.mean().item():.4f} std={pred_t.std().item():.4f} | true: min={true_t.min().item():.4f} max={true_t.max().item():.4f} mean={true_t.mean().item():.4f} std={true_t.std().item():.4f}", 'cyan')
                if pred_height.shape != true_height.shape:
                    true_height = cv2.resize(
                        true_height,
                        (pred_height.shape[1], pred_height.shape[0]),
                        interpolation=cv2.INTER_LINEAR
                    )
                comparison_img = self.draw_sparse_heatmap(pred_height, true_height, cell_size=60)
                cv2.imshow("Sparse Height Comparison", comparison_img)
                cv2.waitKey(1)

            if self.cfg.camera.render_compare_pre_vis:
                scale_factor = 20
                vis_env_id = min(1, visual_pre.size(0) - 1)
                img_np = visual_pre[vis_env_id, 0].detach().cpu().numpy()
                new_size = (int(img_np.shape[1] * scale_factor), int(img_np.shape[0] * scale_factor))
                img_pre_scaled = cv2.resize(img_np, new_size, interpolation=cv2.INTER_LINEAR)

                img_noise_np = self.image_buf[vis_env_id, 0].detach().cpu().numpy()
                img_noise_scaled = cv2.resize(img_noise_np, new_size, interpolation=cv2.INTER_LINEAR)

                img_clean_np = self.image_clean_buf[vis_env_id, 0].detach().cpu().numpy()
                img_clean_scaled = cv2.resize(img_clean_np, new_size, interpolation=cv2.INTER_LINEAR)

                combined = np.hstack((img_noise_scaled, img_pre_scaled, img_clean_scaled))
                cv2.imshow("Noise and Clean Image", combined)
                cv2.waitKey(1)

            if self.use_memory:
                visual_token, self.hidden_states = self.memory_lstm(visual_token, self.hidden_states)

            if self.load_world_model_policy:
                self.obs_dict['image_buf'] = visual_token.to(self.device).detach()
            else:
                self.obs_dict['image_buf'] = visual_token.to(self.device).detach()
        else:
            self.obs_dict['image_buf'] = self.image_buf.to(self.device)

    def compute_world_model_outputs(self, visual_input, batch_size, update_wm=False):
        """Forward and loss for depth (visual) and height map. Returns visual_pre, height_pre, inputs, token, losses."""
        visual_input = torch.nan_to_num(visual_input, nan=0.0, posinf=1.0, neginf=0.0)
        visual_token = self.cnn_encoder(visual_input)
        visual_pre = self.cnn_decoder(
            visual_token,
            encoder_skips=self.cnn_encoder.skip_connections,
            target_size=(self.image_clean_buf.size(2), self.image_clean_buf.size(3))
        )
        visual_pre = visual_pre.clamp(0.0, 1.0)
        target_clean = self.image_clean_buf.clamp(0.0, 1.0)
        visual_mse_loss = self.mse_loss(visual_pre, target_clean)
        visual_l1_loss = self.compute_edge_loss(visual_pre, target_clean)

        obs_height_pre = None
        obs_height_input = None
        height_mse_loss = height_l1_loss = contrastive_loss = height_visual_mse_loss = 0.0
        if self.use_map_decoder:
            n_rows = getattr(self.cfg.terrain, 'num_point_x', 17)
            n_cols = getattr(self.cfg.terrain, 'num_point_y', 11)
            num_points = n_rows * n_cols
            n_size = int((self.heights.shape[1] / max(1, num_points)) ** 0.5)
            obs_height_input = (self.heights / self.obs_scales.height_measurements).view(
                batch_size, 1, n_size * n_rows, n_size * n_cols
            )
            obs_height_input = torch.clamp(obs_height_input, -1.0, 1.0)
            obs_height_input = torch.nan_to_num(obs_height_input, nan=0.0, posinf=1.0, neginf=-1.0)
            if update_wm:
                obs_height_input = obs_height_input.clone().detach().requires_grad_(True)

            height_token = self.map_encoder(obs_height_input)
            obs_height_pre = self.map_decoder(
                height_token,
                encoder_skips=self.map_encoder.skip_connections,
                target_size=(n_rows, n_cols)
            )

            height_mse_loss = self.mse_loss(obs_height_pre, obs_height_input)
            height_l1_loss = self.compute_edge_loss(obs_height_pre, obs_height_input)

            height_token_norm = F.normalize(height_token, p=2, dim=1, eps=1e-8)
            visual_token_32 = visual_token[:, 0:32]
            visual_token_norm = F.normalize(visual_token_32, p=2, dim=1, eps=1e-8)
            if batch_size >= 2:
                sim_matrix = torch.matmul(height_token_norm, visual_token_norm.T) / self.temperature
                labels = torch.arange(batch_size, device=self.device)
                contrastive_loss = self.info_nce_loss(sim_matrix, labels)
                height_visual_mse_loss = self.mse_loss(height_token_norm, visual_token_norm)
            else:
                contrastive_loss = torch.tensor(0.0, device=self.device)
                height_visual_mse_loss = torch.tensor(0.0, device=self.device)


        return visual_pre, obs_height_pre, obs_height_input,visual_token, visual_mse_loss, visual_l1_loss, \
            height_mse_loss, height_l1_loss, contrastive_loss, \
            height_visual_mse_loss

    def compute_edge_loss(self, pred, target):
        """Sobel edge L1 loss for depth/height map reconstruction (B,C,H,W)."""
        import torch
        import torch.nn.functional as F
        sobel_x = torch.tensor(
            [[[-1, 0, 1],
              [-2, 0, 2],
              [-1, 0, 1]]],
            dtype=torch.float32,
            device=pred.device
        )
        sobel_y = torch.tensor(
            [[[-1, -2, -1],
              [0, 0, 0],
              [1, 2, 1]]],
            dtype=torch.float32,
            device=pred.device
        )

        C = pred.shape[1]
        sobel_x = sobel_x.repeat(C, 1, 1, 1)
        sobel_y = sobel_y.repeat(C, 1, 1, 1)

        pred_edge_x = F.conv2d(
            pred,
            weight=sobel_x,
            padding=1,
            groups=C
        )
        pred_edge_y = F.conv2d(pred, weight=sobel_y, padding=1, groups=C)

        target_edge_x = F.conv2d(target, weight=sobel_x, padding=1, groups=C)
        target_edge_y = F.conv2d(target, weight=sobel_y, padding=1, groups=C)

        edge_loss = (
                torch.abs(pred_edge_x - target_edge_x).mean() +
                torch.abs(pred_edge_y - target_edge_y).mean()
        )

        return edge_loss

    def check_termination(self):
        """ Check if environments need to be reset
        """
        self.reset_buf = torch.any(torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1.,
                                   dim=1)

        if self.cfg.terrain.mesh_type == 'gap_parkour':
            # self.reset_buf[self.env_class == 14] *= False
            self.reset_buf[self.env_class == 17] *= False
            self.reset_buf[self.env_class == 14] *= False

            self.reset_buf_1 = torch.any(
                torch.norm(self.contact_forces[:, self.termination_contact_indices_narrow, :], dim=-1) > 1., dim=1)
            self.reset_buf_1[self.env_class != 17] *= False
            self.reset_buf |= self.reset_buf_1

        self.time_out_buf = self.episode_length_buf > self.max_episode_length  # no terminal reward for time-outs
        self.reset_buf |= self.time_out_buf

        if self.cfg.terrain.mesh_type == 'gap_parkour':
            base_id = self.env_class > 2

            base_cutoff = (self.root_states[:, 2] < -0.1)
            base_cutoff &= base_id
            self.reset_buf |= base_cutoff

            min_foot_height, _ = torch.min(self.foot_height, dim=1)
            foot_cutoff = (min_foot_height < -0.1)
            foot_cutoff &= base_id
            self.reset_buf |= foot_cutoff

        if self.cfg.terrain.mesh_type == 'mix':
            # base_id = (self.env_class == 7).nonzero(as_tuple=True)[0]

            base_id = self.env_class == 6
            height_cutoff = self.root_states[:, 2] < -0.2
            height_cutoff &= base_id
            self.reset_buf |= height_cutoff

            # min_foot_height, _ = torch.min(self.foot_height, dim=1)
            # foot_cutoff = (min_foot_height < -0.1)
            # foot_cutoff &= base_id
            # self.reset_buf |= foot_cutoff
    def _height_memory_enabled(self):
        return hasattr(self.cfg, "height_memory") and self.cfg.height_memory.use


    def _hm_x_index(self, x):
        cfg = self.cfg.height_memory
        return int(round((x - cfg.x_min) / cfg.resolution))


    def _init_height_memory(self):
        cfg = self.cfg.height_memory

        self.hm_nx = int(round((cfg.x_max - cfg.x_min) / cfg.resolution)) + 1
        self.hm_ny = int(round((cfg.y_max - cfg.y_min) / cfg.resolution)) + 1

        self.height_memory = torch.zeros(
            self.num_envs,
            self.hm_nx,
            self.hm_ny,
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )

        self.height_memory_confidence = torch.zeros_like(self.height_memory)
        self.height_memory_last_root_z = self.root_states[:, 2].clone()

        self.height_memory_valid = torch.zeros(
            self.num_envs,
            self.hm_nx,
            self.hm_ny,
            device=self.device,
            dtype=torch.bool,
            requires_grad=False,
        )

        # Accumulates sub-cell motion. Important because dx per timestep is usually
        # much smaller than one grid cell.
        self.height_memory_residual_xy = torch.zeros(
            self.num_envs,
            2,
            device=self.device,
            dtype=torch.float,
            requires_grad=False,
        )

        self.hm_debug_frames = []
        self.hm_debug_saved = False
        
        if cfg.debug:
            os.makedirs(cfg.debug_dir, exist_ok=True)

    # def _get_true_height_map_2d(self):
    #         """
    #         Converts MGDP's self.heights vector into [num_envs, nx, ny].

    #         This is privileged simulator data.
    #         We use it only for:
    #         1. creating a fake front scan for the first test
    #         2. comparing estimated below scan against true below scan
    #             """
    #         n_rows = getattr(self.cfg.terrain, "num_point_x", self.hm_nx)
    #         n_cols = getattr(self.cfg.terrain, "num_point_y", self.hm_ny)

    #         true_map = (self.heights / self.obs_scales.height_measurements).view(
    #             self.num_envs,
    #             n_rows,
    #             n_cols,
    #         )

    #         true_map = torch.nan_to_num(
    #             true_map,
    #             nan=0.0,
    #             posinf=1.0,
    #             neginf=-1.0,
    #         )

    #         true_map = torch.clamp(true_map, -1.0, 1.0)

    #         return true_map

    def _get_true_height_map_2d(self):
        """
        Returns the local height map used for:
        1. fake front scan
        2. true below scan comparison

        For debugging, we can replace the simulator height map with a synthetic
        flat map containing one simple obstacle.
            """
        cfg = self.cfg.height_memory

        n_rows = getattr(self.cfg.terrain, "num_point_x", self.hm_nx)
        n_cols = getattr(self.cfg.terrain, "num_point_y", self.hm_ny)

        # ------------------------------------------------------------
        # Synthetic debug terrain: flat map + one rectangular bump
        # ------------------------------------------------------------
        if getattr(cfg, "use_synthetic_height_map", False):
            x_coords = torch.linspace(
                cfg.x_min,
                cfg.x_max,
                n_rows,
                device=self.device,
                dtype=torch.float,
            )

            y_coords = torch.linspace(
                cfg.y_min,
                cfg.y_max,
                n_cols,
                device=self.device,
                dtype=torch.float,
            )

            x_local, y_local = torch.meshgrid(x_coords, y_coords, indexing="ij")

            # Convert local map coordinates to world/env-relative coordinates.
            # For now this assumes yaw is ignored, which matches your current test.
            robot_x = self.root_states[:, 0].view(self.num_envs, 1, 1)
            robot_y = self.root_states[:, 1].view(self.num_envs, 1, 1)

            env_x = self.env_origins[:, 0].view(self.num_envs, 1, 1)
            env_y = self.env_origins[:, 1].view(self.num_envs, 1, 1)

            x_world_rel = robot_x + x_local.unsqueeze(0) - env_x
            y_world_rel = robot_y + y_local.unsqueeze(0) - env_y

            true_map = torch.zeros(
                self.num_envs,
                n_rows,
                n_cols,
                device=self.device,
                dtype=torch.float,
            )

            bump_mask = (
                (x_world_rel >= cfg.synthetic_bump_x_min) &
                (x_world_rel <= cfg.synthetic_bump_x_max) &
                (y_world_rel >= cfg.synthetic_bump_y_min) &
                (y_world_rel <= cfg.synthetic_bump_y_max)
            )

            true_map[bump_mask] = cfg.synthetic_bump_height

            return true_map

        # ------------------------------------------------------------
        # Original simulator privileged height map
        # ------------------------------------------------------------
        true_map = (self.heights / self.obs_scales.height_measurements).view(
            self.num_envs,
            n_rows,
            n_cols,
        )

        true_map = torch.nan_to_num(
            true_map,
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        )

        true_map = torch.clamp(true_map, -1.0, 1.0)

        return true_map

    def _get_front_scan_from_privileged_heights(self):
            """
            First debug version.

            We pretend the robot can only see the front part of the terrain map.
            Later, replace this function with a depth/Warp-to-height projection.
            """
            cfg = self.cfg.height_memory

            true_map = self._get_true_height_map_2d()

            ix0 = self._hm_x_index(cfg.front_x_min)
            ix1 = self._hm_x_index(cfg.front_x_max) + 1

            front_scan = true_map[:, ix0:ix1, :]

            return front_scan
    
    def _shift_height_memory_using_velocity(self, velocity_xy=None):
        """
        Shift + rotate local terrain memory according to robot motion.

        Uses:
            vx, vy      from self.base_lin_vel
            yaw_rate    from self.base_ang_vel[:, 2]

        This version uses grid_sample, so it supports:
            - sub-cell translation
            - yaw rotation
        """
        cfg = self.cfg.height_memory
        res = cfg.resolution

        nx = self.height_memory.shape[1]
        ny = self.height_memory.shape[2]

        # Robot-frame displacement during this timestep
        if velocity_xy is None:
            velocity_xy = self.base_lin_vel[:, :2]
        dx = velocity_xy[:, 0] * self.dt
        dy = velocity_xy[:, 1] * self.dt

        # Yaw rotation during this timestep
        if getattr(cfg, "use_yaw", False):
            dtheta = self.base_ang_vel[:, 2] * self.dt
        else:
            dtheta = torch.zeros_like(self.base_ang_vel[:, 2])

        # Coordinates of the NEW map grid, in robot frame
        x_coords = torch.linspace(
            cfg.x_min,
            cfg.x_max,
            nx,
            device=self.device,
            dtype=torch.float,
        )

        y_coords = torch.linspace(
            cfg.y_min,
            cfg.y_max,
            ny,
            device=self.device,
            dtype=torch.float,
        )

        x_new, y_new = torch.meshgrid(x_coords, y_coords, indexing="ij")
        x_new = x_new.unsqueeze(0).repeat(self.num_envs, 1, 1)
        y_new = y_new.unsqueeze(0).repeat(self.num_envs, 1, 1)

        c = torch.cos(dtheta).view(self.num_envs, 1, 1)
        s = torch.sin(dtheta).view(self.num_envs, 1, 1)

        dx = dx.view(self.num_envs, 1, 1)
        dy = dy.view(self.num_envs, 1, 1)

        # Inverse warp:
        # For every point in the new map, find where it came from in the old map.
        #
        # p_old = R(dtheta) * p_new + displacement
        x_old = c * x_new - s * y_new + dx
        y_old = s * x_new + c * y_new + dy

        # Convert physical coordinates to grid indices
        ix_old = (x_old - cfg.x_min) / res
        iy_old = (y_old - cfg.y_min) / res

        # grid_sample expects normalized coordinates:
        #   horizontal axis = y index
        #   vertical axis   = x index
        grid_y = 2.0 * iy_old / max(ny - 1, 1) - 1.0
        grid_x = 2.0 * ix_old / max(nx - 1, 1) - 1.0

        grid = torch.stack((grid_y, grid_x), dim=-1)

        memory_input = (
            self.height_memory * self.height_memory_confidence
        ).unsqueeze(1)
        valid_input = self.height_memory_confidence.unsqueeze(1)

        warped_memory = F.grid_sample(
            memory_input,
            grid,
            mode= "bilinear", 
            padding_mode="zeros",
            align_corners=True,
        )

        warped_valid = F.grid_sample(
            valid_input,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )

        self.height_memory = warped_memory[:, 0]
        shifted_confidence = warped_valid[:, 0].clamp(0.0, 1.0)
        epsilon = 1e-6
        shifted_height = warped_memory[:, 0] / shifted_confidence.clamp_min(epsilon)
        self.height_memory_confidence = shifted_confidence
        self.height_memory = torch.where(
            shifted_confidence > epsilon,
            shifted_height,
            torch.zeros_like(shifted_height),
        )
        self.height_memory_valid = shifted_confidence > 0.5

        # self.height_memory = self.height_memory * self.height_memory_valid.float()
    
    # def _shift_height_memory_using_velocity(self):
    #         """
    #         Shift the local terrain memory according to robot motion.

    #         If the robot moves forward, the terrain should move backward
    #         in the robot frame.
    #         """
    #         cfg = self.cfg.height_memory
    #         res = cfg.resolution

    #         # Robot-frame displacement during this timestep
    #         dx = self.base_lin_vel[:, 0] * self.dt
    #         dy = self.base_lin_vel[:, 1] * self.dt

    #         # Accumulate because dx, dy are usually smaller than 0.1 m per timestep
    #         self.height_memory_residual_xy[:, 0] += dx
    #         self.height_memory_residual_xy[:, 1] += dy

    #         # Convert accumulated displacement into integer grid-cell shifts
    #         cell_shift = torch.trunc(self.height_memory_residual_xy / res).long()

    #         # Remove the part already applied
    #         self.height_memory_residual_xy -= cell_shift.float() * res

    #         new_memory = torch.zeros_like(self.height_memory)
    #         new_valid = torch.zeros_like(self.height_memory_valid)

    #         nx = self.height_memory.shape[1]
    #         ny = self.height_memory.shape[2]

    #         for env_id in range(self.num_envs):
    #             sx = int(cell_shift[env_id, 0].item())
    #             sy = int(cell_shift[env_id, 1].item())

    #             # No movement large enough to shift one grid cell
    #             if sx == 0 and sy == 0:
    #                 new_memory[env_id] = self.height_memory[env_id]
    #                 new_valid[env_id] = self.height_memory_valid[env_id]
    #                 continue

    #             # Terrain moves opposite to robot motion:
    #             # if robot moves +x, old terrain points move toward smaller x indices.
    #             src_x0 = max(0, sx)
    #             src_x1 = min(nx, nx + sx)
    #             dst_x0 = max(0, -sx)
    #             dst_x1 = min(nx, nx - sx)

    #             src_y0 = max(0, sy)
    #             src_y1 = min(ny, ny + sy)
    #             dst_y0 = max(0, -sy)
    #             dst_y1 = min(ny, ny - sy)

    #             if src_x1 <= src_x0 or src_y1 <= src_y0:
    #                 continue

    #             new_memory[
    #                 env_id,
    #                 dst_x0:dst_x1,
    #                 dst_y0:dst_y1,
    #             ] = self.height_memory[
    #                 env_id,
    #                 src_x0:src_x1,
    #                 src_y0:src_y1,
    #             ]

    #             new_valid[
    #                 env_id,
    #                 dst_x0:dst_x1,
    #                 dst_y0:dst_y1,
    #             ] = self.height_memory_valid[
    #                 env_id,
    #                 src_x0:src_x1,
    #                 src_y0:src_y1,
    #             ]

    #         self.height_memory = new_memory
    #         self.height_memory_valid = new_valid
        
    def _insert_front_scan_into_memory(self, front_scan, front_valid):
        cfg = self.cfg.height_memory

        ix0 = self._hm_x_index(cfg.front_x_min)
        ix1 = ix0 + front_scan.shape[1]

        if front_scan.shape[2] != self.height_memory.shape[2]:
            raise RuntimeError(
                f"front_scan y-size {front_scan.shape[2]} does not match "
                f"height_memory y-size {self.height_memory.shape[2]}"
            )

        front_memory = self.height_memory[:, ix0:ix1, :]
        front_confidence = self.height_memory_confidence[:, ix0:ix1, :]
        self.height_memory[:, ix0:ix1, :] = torch.where(
            front_valid,
            front_scan,
            front_memory,
        )
        self.height_memory_confidence[:, ix0:ix1, :] = torch.where(
            front_valid,
            torch.ones_like(front_confidence),
            front_confidence,
        )
        self.height_memory_valid = self.height_memory_confidence > 0.5

    def _extract_below_robot_scan(self, map_tensor):
        cfg = self.cfg.height_memory

        ix0 = self._hm_x_index(cfg.below_x_min)
        ix1 = self._hm_x_index(cfg.below_x_max) + 1

        return map_tensor[:, ix0:ix1, :]
    
    # def _update_height_memory(self):
    #     """
    #     Main rolling-map update.

    #     Test version:
    #     insert current front scan first,
    #     then shift memory using current velocity.
    #     """

    #     # 1. Get current front scan
    #     front_scan = self._get_front_scan_from_privileged_heights()
    #     self.current_front_scan = front_scan

    #     # 2. Insert current front scan into memory
    #     self._insert_front_scan_into_memory(front_scan)

    #     # 3. Shift memory according to robot motion
    #     self._shift_height_memory_using_velocity()

    #     # 4. Extract estimated below scan
    #     self.estimated_below_scan = self._extract_below_robot_scan(self.height_memory)

    #     # 5. Extract true below scan for debugging
    #     true_map = self._get_true_height_map_2d()
    #     self.true_below_scan = self._extract_below_robot_scan(true_map)

    #     # 6. Valid mask for below scan
    #     self.below_scan_valid = self._extract_below_robot_scan(self.height_memory_valid)

    #     valid_float = self.below_scan_valid.float()

    #     self.raw_below_scan_error = (
    #         self.estimated_below_scan - self.true_below_scan
    #     )

    #     self.below_scan_error = self.raw_below_scan_error * valid_float

    #     self.obs_dict["height_memory"] = self.height_memory.detach()
    #     self.obs_dict["estimated_below_scan"] = self.estimated_below_scan.detach()
    def _update_height_memory(self, velocity_xy=None, emit_debug=True): #main version
        """
        Main rolling-map update.

        Uses:
            - robot velocity
            - front scan

        Produces:
            - self.height_memory
            - self.estimated_below_scan
            - self.true_below_scan
            - self.below_scan_error
        """
        current_root_z = self.root_states[:, 2]
        delta_root_z = current_root_z - self.height_memory_last_root_z

        height_memory_diagnostic = getattr(
            self, "reference_height_memory_diagnostic", None
        )
        if height_memory_diagnostic is not None:
            height_memory_diagnostic.before_update()

        # 1. Shift old memory according to horizontal/yaw robot motion
        self._shift_height_memory_using_velocity(velocity_xy=velocity_xy)
        if height_memory_diagnostic is not None:
            height_memory_diagnostic.after_shift()

        # 2. Re-reference historical clearance to the current root height
        historical_valid = self.height_memory_confidence > 1e-6
        self.height_memory = torch.where(
            historical_valid,
            (self.height_memory + delta_root_z[:, None, None]).clamp(-1.0, 1.0),
            torch.zeros_like(self.height_memory),
        )

        # 3. Fuse a newly captured camera front grid, if available
        if self.camera_front_updated_this_step:
            self._insert_front_scan_into_memory(
                self.camera_front_height_raw,
                self.camera_front_height_valid,
            )
        if height_memory_diagnostic is not None:
            height_memory_diagnostic.after_fusion()

        # 4. Extract estimated below scan
        self.estimated_below_height = self.height_memory[:, 0:6, :]
        self.estimated_below_confidence = self.height_memory_confidence[:, 0:6, :]
        self.estimated_below_valid = self.estimated_below_confidence > 0.5

        true_clearance = torch.clamp(
            self.root_states[:, 2].unsqueeze(1) - self.measured_heights,
            -1.0,
            1.0,
        )
        self.true_below_height = true_clearance.reshape(
            self.num_envs,
            self.cfg.terrain.num_point_x,
            self.cfg.terrain.num_point_y,
        )[:, 0:6, :]

        self.estimated_below_scan = self.estimated_below_height
        self.true_below_scan = self.true_below_height
        self.below_scan_valid = self.estimated_below_valid

        # 7. Error only where memory is valid --> All instead of only valid points
        self.raw_below_scan_error = (
            self.estimated_below_scan - self.true_below_scan
        )
        self.below_scan_error = self.raw_below_scan_error * self.below_scan_valid.float()

        self.height_memory_last_root_z = current_root_z.clone()

        if emit_debug and (
            self.global_counter % 100 == 0 or self.metric_depth_update_counter % 100 == 0
        ):
            valid = self.estimated_below_valid[0]
            valid_count = int(valid.sum().item())
            valid_confidence = self.estimated_below_confidence[0][valid]
            if valid_count > 0:
                signed_error = self.estimated_below_height[0][valid] - self.true_below_height[0][valid]
                print(
                    f"[Rolling below vs true] estimated_shape={tuple(self.estimated_below_height.shape)}, "
                    f"true_shape={tuple(self.true_below_height.shape)}, "
                    f"valid={valid_count}/66, coverage={100.0 * valid_count / 66.0:.2f}%, "
                    f"confidence=[{valid_confidence.min().item():.6f}, {valid_confidence.max().item():.6f}], "
                    f"signed_mean={signed_error.mean().item():.6f}, "
                    f"mae={signed_error.abs().mean().item():.6f}, "
                    f"rmse={torch.sqrt(torch.mean(signed_error ** 2)).item():.6f}, "
                    f"max_abs={signed_error.abs().max().item():.6f}, "
                    f"signed_std={signed_error.std(unbiased=False).item():.6f}, "
                    f"root_z={current_root_z[0].item():.6f}, "
                    f"delta_root_z={delta_root_z[0].item():.6f}, "
                    f"all_finite={bool(torch.isfinite(signed_error).all().item())}, "
                    f"camera_fused={self.camera_front_updated_this_step}",
                    flush=True,
                )
            else:
                print(
                    f"[Rolling below vs true] estimated_shape={tuple(self.estimated_below_height.shape)}, "
                    f"true_shape={tuple(self.true_below_height.shape)}, valid=0/66, coverage=0.00%, "
                    f"confidence=none, signed_mean=none, mae=none, rmse=none, "
                    f"max_abs=none, signed_std=none, root_z={current_root_z[0].item():.6f}, "
                    f"delta_root_z={delta_root_z[0].item():.6f}, all_finite=True, "
                    f"camera_fused={self.camera_front_updated_this_step}",
                    flush=True,
                )
        # if self.global_counter % 100 == 0:
        #     mae = torch.abs(self.below_scan_error).mean()
        #     rmse = torch.sqrt(torch.mean(self.below_scan_error ** 2))
        #     print(f"[HM error] step={self.global_counter}, MAE={mae.item():.4f}, RMSE={rmse.item():.4f}", flush=True)

        if emit_debug and self.global_counter % 100 == 0:
            print(
                f"[HM motion] step={self.global_counter}, "
                f"vx={self.base_lin_vel[0, 0].item():.4f}, "
                f"vy={self.base_lin_vel[0, 1].item():.4f}, "
                f"yaw_rate={self.base_ang_vel[0, 2].item():.4f}",
                flush=True,
            )

        if emit_debug and self.global_counter % 100 == 0:
            print(
                f"[HM command] step={self.global_counter}, "
                f"cmd_x={self.commands[0, 0].item():.4f}, "
                f"cmd_y={self.commands[0, 1].item():.4f}, "
                f"cmd_yaw={self.commands[0, 2].item():.4f}",
                flush=True,
            )    

        if emit_debug and self.global_counter % 100 == 0:
            print(
                f"[HM motion] step={self.global_counter}, "
                f"vx={self.base_lin_vel[0, 0].item():.4f}, "
                f"vy={self.base_lin_vel[0, 1].item():.4f}, "
                f"yaw_rate={self.base_ang_vel[0, 2].item():.4f}",
                flush=True,
            )

        if emit_debug and self.global_counter == 100:
            print("========== HEIGHT MEMORY DEBUG ==========", flush=True)
            print("step:", self.global_counter, flush=True)
            print("self.heights shape:", self.heights.shape, flush=True)
            print("height_memory shape:", self.height_memory.shape, flush=True)
            print("front_scan shape:", self.current_front_scan.shape, flush=True)
            print("estimated_below_scan shape:", self.estimated_below_scan.shape, flush=True)
            print("true_below_scan shape:", self.true_below_scan.shape, flush=True)
            print("below_scan_error shape:", self.below_scan_error.shape, flush=True)
            print("=========================================", flush=True)

    def _maybe_save_height_memory_debug(self):
        cfg = self.cfg.height_memory

        if not cfg.debug:
            return

        print(
            f"[HM debug called] step={self.global_counter}, "
            f"debug={cfg.debug}, "
            f"saved={self.hm_debug_saved}, "
            f"interval={cfg.debug_save_interval}, "
            f"frames={len(self.hm_debug_frames)}, "
            f"max_frames={cfg.debug_max_frames}, "
            f"cwd={os.getcwd()}",
            flush=True,
        )

        if self.hm_debug_saved:
            return

        if self.global_counter % cfg.debug_save_interval != 0:
            return

        env_id = min(cfg.debug_env_id, self.num_envs - 1)

        frame = {
            "step": int(self.global_counter),
            "front_scan": self.current_front_scan[env_id].detach().cpu(),
            "height_memory": self.height_memory[env_id].detach().cpu(),
            "height_memory_valid": self.height_memory_valid[env_id].detach().cpu(),
            "estimated_below_scan": self.estimated_below_scan[env_id].detach().cpu(),
            "true_below_scan": self.true_below_scan[env_id].detach().cpu(),
            "below_scan_error": self.below_scan_error[env_id].detach().cpu(),
            "base_lin_vel": self.base_lin_vel[env_id].detach().cpu(),
            "raw_below_scan_error": self.raw_below_scan_error[env_id].detach().cpu(),
            "below_scan_valid": self.below_scan_valid[env_id].detach().cpu(),
        }

        self.hm_debug_frames.append(frame)

        print(
            f"[HM debug appended] frames={len(self.hm_debug_frames)}",
            flush=True,
        )

        if len(self.hm_debug_frames) >= cfg.debug_max_frames:
            save_path = os.path.join(cfg.debug_dir, "height_memory_debug.pt")
            torch.save(self.hm_debug_frames, save_path)
            self.hm_debug_saved = True
            print(f"[height_memory] Saved debug frames to: {save_path}")


    def compute_observations(self):
        """ Computes observations """
        super().compute_observations()

        self.camera_front_updated_this_step = False
        if self.use_camera:
            if self.global_counter % self.cfg.camera.update_interval == 0:
                self.get_camera_sensor()

        if self._height_memory_enabled():
            self._update_height_memory()
            paired_evaluator = getattr(self, "paired_height_memory_evaluator", None)
            if paired_evaluator is not None:
                paired_evaluator.after_reference_update()
            self._maybe_save_height_memory_debug()

        if not self.use_camera and self.use_world_model:
            self.visual_mse_loss = torch.tensor(0.0, device=self.device)
            self.visual_l1_loss = torch.tensor(0.0, device=self.device)
            self.height_mse_loss = torch.tensor(0.0, device=self.device)
            self.height_l1_loss = torch.tensor(0.0, device=self.device)
            self.contrastive_loss = torch.tensor(0.0, device=self.device)
            self.height_visual_mse_loss = torch.tensor(0.0, device=self.device)
            self.total_wm_loss = torch.tensor(0.0, device=self.device)

    def reset(self):
        super().reset()
        if self.use_memory:
            self.memory_lstm.hidden_states = None
        if self.use_camera is True:
            if self.use_world_model is True:
                x_cnn = self.image_buf.to(self.device)
                visual_token = self.cnn_encoder(x_cnn)
                if self.use_memory:
                    visual_token, self.hidden_states = self.memory_lstm(visual_token, None)
                self.obs_dict['image_buf'] = visual_token.to(self.device)
            else:
                self.obs_dict['image_buf'] = self.image_buf.to(self.device)
        else:
            pass
        return self.obs_dict

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)

        if self._height_memory_enabled():
            self.height_memory[env_ids] = 0.0
            self.height_memory_confidence[env_ids] = 0.0
            self.height_memory_last_root_z[env_ids] = self.root_states[env_ids, 2]
            self.height_memory_valid[env_ids] = False
            self.height_memory_residual_xy[env_ids] = 0.0
            paired_evaluator = getattr(self, "paired_height_memory_evaluator", None)
            if paired_evaluator is not None:
                paired_evaluator.on_reset(env_ids)
            height_memory_diagnostic = getattr(
                self, "reference_height_memory_diagnostic", None
            )
            if height_memory_diagnostic is not None:
                height_memory_diagnostic.on_reset(env_ids)

        if self.use_camera is True and self.use_memory is True:
            self.memory_lstm.reset(self.reset_buf)

    def step(self, actions):
        super().step(actions)
        self.global_counter += 1

        return self.obs_dict, self.rew_buf, self.reset_buf, self.extras

    def _post_physics_step_callback(self):
        real_vel = torch.norm(self.base_lin_vel[:, :2], dim=1)
        self.mask_pace = (real_vel < self.cfg.rewards.gait_threshold[0])
        self.mask_trot = (real_vel <= self.cfg.rewards.gait_threshold[1]) & (
                real_vel >= self.cfg.rewards.gait_threshold[0])
        self.mask_bound = (real_vel > self.cfg.rewards.gait_threshold[1])

        super()._post_physics_step_callback()

    def _init_buffers(self):
        super()._init_buffers()
        if self._height_memory_enabled():
            self._init_height_memory()

    def _reset_root_states(self, env_ids):
        if self.cfg.terrain.mesh_type == 'gap_parkour':
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :2] += self.env_origins[env_ids, :2]

            self.env_list = self.env_class[env_ids]
            self.env_ids = env_ids[self.env_list != 17]
            self.root_states[self.env_ids, :2] += torch_rand_float(-0.2, 0.2, (len(self.env_ids), 2),
                                                                   device=self.device)

        elif self.cfg.terrain.mesh_type == 'mix':
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]

            # print('env_ids',env_ids)
            self.env_list = self.env_class[env_ids]
            self.env_ids_step = env_ids[self.env_list == 5]
            self.env_ids_gap = env_ids[self.env_list == 6]
            self.env_ids_other = env_ids[(self.env_list != 5) & (self.env_list != 6)]

            if len(self.env_ids_step) > 0:
                self.root_states[self.env_ids_step, 0:1] -= torch_rand_float(2., 3., (len(self.env_ids_step), 1),
                                                                             device=self.device)
            if len(self.env_ids_gap) > 0:
                self.root_states[self.env_ids_gap, 0:1] -= torch_rand_float(0, 0.4, (len(self.env_ids_gap), 1),
                                                                            device=self.device)
            # if len(self.env_ids_other) > 0:
            #     self.root_states[self.env_ids_other, :2] += torch_rand_float(-0.5, 0.5, (len(self.env_ids_other), 2),
            #                                                                  device=self.device)

        else:
            # base position
            if self.custom_origins:
                self.root_states[env_ids] = self.base_init_state
                self.root_states[env_ids, :3] += self.env_origins[env_ids]
                self.root_states[env_ids, :2] += torch_rand_float(-0.5, 0.5, (len(env_ids), 2), device=self.device)
                # xy position within 1m of the center
            else:
                self.root_states[env_ids] = self.base_init_state
                self.root_states[env_ids, :3] += self.env_origins[env_ids]
        # base velocities
        # self.root_states[env_ids, 7:8] = torch_rand_float(0, 0.5, (len(env_ids), 1),
        #                                                   device=self.device)  # [7:10]: lin vel, [10:13]: ang vel

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_states),
                                                     gymtorch.unwrap_tensor(env_ids_int32),
                                                     len(env_ids_int32))

    def _reward_motion_trot(self):
        # cosmetic penalty for motion
        rew1 = torch.sum(torch.abs(self.dof_pos[:, [0, 1, 2]] - self.dof_pos[:, [9, 10, 11]]), dim=1)
        rew2 = torch.sum(torch.abs(self.dof_pos[:, [3, 4, 5]] - self.dof_pos[:, [6, 7, 8]]), dim=1)
        rew = rew1 + rew2
        # rew[~self.mask_trot] *= 0

        rew[self.terrain_levels > self.cfg.env.env_gait] *= 0
        if self.terrain_adaptive_reward:
            if self.cfg.terrain.mesh_type in ["mix"]:
                rew[self.env_class == 5] *= 0.0
                rew[self.env_class == 6] *= 0
            elif self.cfg.terrain.mesh_type in ["gap_parkour"]:
                mask_step = (self.env_class == 1) | (self.env_class == 2)
                rew[mask_step] *= 1
                rew[self.env_class == 3] *= 0.1
                rew[self.env_class == 13] *= 0
                rew[self.env_class == 14] *= 0
                rew[self.env_class == 15] *= 0
                rew[self.env_class == 16] *= 1
                rew[self.env_class == 17] *= 1
        else:
            pass
        mask = self.common_step_counter > 2e4
        rew[mask] *= 0
        return rew

    def _reward_motion_bound(self):
        # cosmetic penalty for motion
        rew1 = torch.sum(torch.abs(self.dof_pos[:, [0, 1, 2]] - self.dof_pos[:, [3, 4, 5]]), dim=1)
        rew2 = torch.sum(torch.abs(self.dof_pos[:, [9, 10, 11]] - self.dof_pos[:, [6, 7, 8]]), dim=1)
        rew = rew1 + rew2
        rew[~self.mask_bound] *= 0
        return rew

    def _reward_motion_pace(self):
        # cosmetic penalty for motion
        rew1 = torch.sum(torch.abs(self.dof_pos[:, [0, 1, 2]] - self.dof_pos[:, [6, 7, 8]]), dim=1)
        rew2 = torch.sum(torch.abs(self.dof_pos[:, [9, 10, 11]] - self.dof_pos[:, [3, 4, 5]]), dim=1)
        rew = rew1 + rew2
        rew[~self.mask_pace] *= 0
        return rew

    def _reward_collision(self):
        # Penalize collisions on selected bodies
        rew = torch.sum(1. * (torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1),
                        dim=1)

        if self.terrain_adaptive_reward:
            if self.cfg.terrain.mesh_type in ["mix"]:
                rew[self.env_class == 5] *= 0.0
                rew[self.env_class == 6] *= 0
            elif self.cfg.terrain.mesh_type in ["gap_parkour"]:
                mask_step = (self.env_class == 1) | (self.env_class == 2)
                rew[mask_step] *= 0.2
                rew[self.env_class == 3] *= 0.1
                rew[self.env_class == 13] *= 0.2
                rew[self.env_class == 14] *= 10
                rew[self.env_class == 15] *= 10
                rew[self.env_class == 16] *= 0.2
                rew[self.env_class == 17] *= 0

        return rew

    def _reward_tracking_ang_vel(self):
        # Tracking of angular velocity commands (yaw)
        ang_vel_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        rew = torch.exp(-ang_vel_error / self.cfg.rewards.tracking_sigma)

        return rew

    def _reward_tracking_lin_vel(self):
        # Tracking of linear velocity commands (xy axes)
        lin_vel = self.base_lin_vel[:, :2].clone()

        lin_vel_clip = torch.tensor(self.cfg.rewards.lin_vel_clip,
                                    dtype=self.commands.dtype,
                                    device=self.commands.device)

        large_value = torch.tensor(1e5,
                                   dtype=self.commands.dtype,
                                   device=self.commands.device)

        lin_vel_upper_bound = torch.where(self.commands[:, :2] < 0,
                                          large_value,
                                          self.commands[:, :2] + lin_vel_clip)

        lin_vel_lower_bound = torch.where(self.commands[:, :2] > 0,
                                          -large_value,
                                          self.commands[:, :2] - lin_vel_clip)

        clip_lin_vel = torch.clip(lin_vel, lin_vel_lower_bound, lin_vel_upper_bound)

        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - clip_lin_vel), dim=1)
        tracking_sigma = torch.tensor(self.cfg.rewards.tracking_sigma,
                                      dtype=self.commands.dtype,
                                      device=self.commands.device)

        rew = torch.exp(-lin_vel_error / tracking_sigma)

        return rew


    def _reward_lin_vel_z(self):
        # Penalize z axis base linear velocity
        rew = torch.square(self.base_lin_vel[:, 2])
        # print(self.env_class)
        if self.terrain_adaptive_reward:
            if self.cfg.terrain.mesh_type in ["mix"]:
                rew[self.env_class == 5] *= 0.25
                rew[self.env_class == 6] *= 0.25
            elif self.cfg.terrain.mesh_type in ["gap_parkour"]:
                mask_step = (self.env_class == 1) | (self.env_class == 2)
                rew[mask_step] *= 0.25
                rew[self.env_class == 3] *= 0.05
                rew[self.env_class == 4] *= 0.05
                rew[self.env_class == 7] *= 0.05

                rew[self.env_class == 13] *= 0.1
                rew[self.env_class == 14] *= 1.0
                rew[self.env_class == 15] *= 0.01
                rew[self.env_class == 16] *= 1.0
                rew[self.env_class == 17] *= 1.0
        else:
            pass

        return rew

    def _reward_orientation(self):
        # Penalize non flat base orientation
        rew = torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)
        if self.terrain_adaptive_reward:
            if self.cfg.terrain.mesh_type in ["mix"]:
                rew[self.env_class == 5] *= 0.25
                rew[self.env_class == 1] *= 1
            elif self.cfg.terrain.mesh_type in ["gap_parkour"]:
                mask_step = (self.env_class == 1) | (self.env_class == 2)
                rew[mask_step] *= 0.25
                rew[self.env_class == 3] *= 1.0
                rew[self.env_class == 4] *= 1.0
                rew[self.env_class == 13] *= 0.01
                rew[self.env_class == 14] *= 1.0
                rew[self.env_class == 15] *= 0.01
                rew[self.env_class == 16] *= 1.0
                rew[self.env_class == 17] *= 0.0
        else:
            pass

        return rew
    def _reward_nav_point(self):
        rew = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)

        if not self.terrain_adaptive_reward:
            return rew
        if self.cfg.terrain.mesh_type in ["gap_parkour"]:
            mask = self.env_class == 17
            if not torch.any(mask):
                return rew

            current_levels = self.terrain_levels[mask].float()
            current_levels = torch.clamp(current_levels, min=1.0)

            robot_pos = self.root_states[mask]

            terrain_level = torch.from_numpy(self.terrain.goals_narrow.astype(np.float32)).to(self.device)
            target_pos = terrain_level[self.terrain_levels[mask].long()]

            distance = torch.norm(robot_pos[:, :1] - target_pos[:, :1], dim=1)
            base_rew = torch.exp(-distance / 10)

            total_rew = ((current_levels - 1) + base_rew) * 1
            rew[mask] = total_rew

        return rew

    def _reward_nav_in_command_direction(self):
        """Penalize standing still with move command; reward moving in command direction."""
        command = self.commands[:, 0]
        command_magnitude = torch.abs(command)

        velocity = self.base_lin_vel[:, 0]
        velocity_magnitude = torch.abs(velocity)

        stop_penalty = (velocity_magnitude < 0.2) * (command_magnitude > 0.2) * 1.0

        direction_reward = velocity / velocity_magnitude * 1

        rew = -stop_penalty + direction_reward

        if self.terrain_adaptive_reward:
            rew[self.env_class != 17] *= 0

        return rew

    def _reward_nav_collision(self):
        rew = torch.sum(
            1. * (torch.norm(self.contact_forces[:, self.penalised_contact_narrow_indices, :], dim=-1) > 0.1), dim=1)
        if self.terrain_adaptive_reward and self.cfg.terrain.mesh_type in ["gap_parkour"]:
            rew[self.env_class != 17] *= 0
        return rew

    def _reward_feet_air_time(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        contact_filt = torch.logical_or(contact, self.last_contacts)
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.0) * contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum(
            (self.feet_air_time - 0.5) * first_contact, dim=1
        )  # reward only on first contact with the ground
        rew_airTime *= (
                torch.norm(self.commands[:, :2], dim=1) > 0.1
        )  # no reward for zero command
        self.feet_air_time *= ~contact_filt

        # if self.cfg.terrain.mesh_type in ["gap_parkour"]:
        #     mask_step = (self.env_class == 1) | (self.env_class == 2)
        #     rew_airTime[mask_step] *= 0.5
        #     rew_airTime[self.env_class == 3] *= 0.5
        #     rew_airTime[self.env_class == 13] *= 0.25
        #     rew_airTime[self.env_class == 14] *= 2
        #     rew_airTime[self.env_class == 15] *= 0.25
        #     rew_airTime[self.env_class == 16] *= 2
        #     rew_airTime[self.env_class == 17] *= 2
        return rew_airTime



    def _reward_feet_edge(self):
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        contact_filt = torch.logical_or(contact, self.last_contacts)

        feet_pos_xy = ((self.rigid_body_state[:, self.feet_indices,
        :2] + self.terrain.cfg.border_size) / self.cfg.terrain.horizontal_scale).round().long()  # (num_envs, 4, 2)
        feet_pos_xy[..., 0] = torch.clip(feet_pos_xy[..., 0], 0, self.x_edge_mask.shape[0] - 1)
        feet_pos_xy[..., 1] = torch.clip(feet_pos_xy[..., 1], 0, self.x_edge_mask.shape[1] - 1)
        feet_at_edge = self.x_edge_mask[feet_pos_xy[..., 0], feet_pos_xy[..., 1]]
        # print('x_edge_mask', feet_at_edge)
        self.feet_at_edge = contact_filt & feet_at_edge

        rew = (self.terrain_levels > 0) * torch.sum(self.feet_at_edge, dim=-1)
        rew = rew.to(torch.float32)
        if self.terrain_adaptive_reward and self.cfg.terrain.mesh_type in ["gap_parkour"]:
            mask_step = ((self.env_class == 0) | (self.env_class == 1) | (self.env_class == 2) |
                         (self.env_class == 17) | (self.env_class == 15) | (self.env_class == 16))
            rew[mask_step] *= 0

        return rew


    def _resample_easy_commands(self, env_ids):
        self.commands[env_ids, 0] = torch_rand_float(self.command_ranges["lin_vel_x"][0],
                                                     self.command_ranges["lin_vel_x"][1],
                                                     (len(env_ids), 1),
                                                     device=self.device).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(self.command_ranges["lin_vel_y"][0],
                                                     self.command_ranges["lin_vel_y"][1],
                                                     (len(env_ids), 1),
                                                     device=self.device).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(self.command_ranges["heading"][0],
                                                         self.command_ranges["heading"][1],
                                                         (len(env_ids), 1),
                                                         device=self.device).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(self.command_ranges["ang_vel_yaw"][0],
                                                         self.command_ranges["ang_vel_yaw"][1],
                                                         (len(env_ids), 1),
                                                         device=self.device).squeeze(1)

    def _resample_hard_commands(self, env_ids):
        self.commands[env_ids, 0] = torch_rand_float(self.command_ranges["new_lin_vel_x"][0],
                                                     self.command_ranges["new_lin_vel_x"][1],
                                                     (len(env_ids), 1),
                                                     device=self.device).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(self.command_ranges["new_lin_vel_y"][0],
                                                     self.command_ranges["new_lin_vel_y"][1],
                                                     (len(env_ids), 1),
                                                     device=self.device).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(self.command_ranges["new_heading"][0],
                                                         self.command_ranges["new_heading"][1],
                                                         (len(env_ids), 1),
                                                         device=self.device).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(self.command_ranges["new_ang_vel_yaw"][0],
                                                         self.command_ranges["new_ang_vel_yaw"][1],
                                                         (len(env_ids), 1),
                                                         device=self.device).squeeze(1)

    def _resample_commands(self, env_ids):
        if env_ids.numel() == 0:
            return

        env_list = self.env_class[env_ids]

        if self.cfg.terrain.mesh_type in ["mix"]:
            easy_mask = (env_list == 0) | (env_list == 1) | (env_list == 2) | (env_list == 3) | (env_list == 4)
        if self.cfg.terrain.mesh_type in ["gap_parkour"]:
            easy_mask = (env_list == 0) | (env_list == 1) | (env_list == 2)

        easy_ids = env_ids[easy_mask]
        hard_ids = env_ids[~easy_mask]

        if easy_ids.numel() > 0 or hard_ids.numel() > 0:
            if self.common_step_counter < 2e6:
                self._resample_easy_commands(easy_ids)
                self._resample_hard_commands(hard_ids)
            else:
                self._resample_easy_commands(easy_ids)
                self._resample_hard_commands(hard_ids)
        # set small commands to zero
        if self.cfg.commands.zero_command and env_ids.numel() > 0:
            self.commands[env_ids, :2] *= (torch.norm(self.commands[env_ids, :2], dim=1) > 0.2).unsqueeze(1)

    def _update_terrain_curriculum(self, env_ids):
        """ Implements the game-inspired curriculum.

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # Implement Terrain curriculum
        if not self.init_done:
            # don't change on initial reset
            return
        if self.cfg.terrain.mesh_type in ["gap_parkour"]:
            adjust_dis = to_torch((self.cfg.init_state.pos[0:2]), device=self.device)
            real_dis = self.root_states[env_ids, :2] - self.env_origins[env_ids, :2]
            distance = torch.norm(real_dis - adjust_dis, dim=1)
        else:
            distance = torch.norm(self.root_states[env_ids, :2] - self.env_origins[env_ids, :2], dim=1)

        # robots that walked far enough progress to harder terains
        move_up = distance > self.terrain.env_length / 2
        # robots that walked less than half of their required distance go to simpler terrains
        move_down = (distance < torch.norm(self.commands[env_ids, :2],
                                           dim=1) * self.max_episode_length_s * 0.5) * ~move_up
        self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
        # Robots that solve the last level are sent to a random one
        self.terrain_levels[env_ids] = torch.where(self.terrain_levels[env_ids] >= self.max_terrain_level,
                                                   torch.randint_like(self.terrain_levels[env_ids],
                                                                      self.max_terrain_level),
                                                   torch.clip(self.terrain_levels[env_ids],
                                                              0))  # (the minumum level is zero)
        self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]

        if self.cfg.terrain.mesh_type in ["mix"]:
            self.env_class[env_ids] = self.terrain_class[self.terrain_levels[env_ids], self.terrain_types[env_ids]]
        if self.cfg.terrain.mesh_type in ["gap_parkour"]:
            self.env_class[env_ids] = self.terrain_class[self.terrain_levels[env_ids], self.terrain_types[env_ids]]

    def _compute_torques(self, actions):
        """Compute torques from actions.
            Actions can be interpreted as position or velocity targets given to a PD controller, or directly as scaled torques.
            [NOTE]: torques must have the same dimension as the number of DOFs, even if some DOFs are not actuated.

        Args:
            actions (torch.Tensor): Actions

        Returns:
            [torch.Tensor]: Torques sent to the simulation
        """
        # pd controller
        actions_scaled = actions * self.cfg.control.action_scale
        control_type = self.cfg.control.control_type

        if control_type == "P":
            self.joint_pos_target = actions_scaled + self.default_dof_pos

            if self.cfg.domain_rand.randomize_action_latency:
                self.joint_pos_target = self.joint_pos_target + self.motor_offsets

                # self.joint_pos_target  = torch.clip(self.joint_pos_target , self.dof_pos_limits[:, 0], self.dof_pos_limits[:, 1])

                torques = (self.p_gains * (self.joint_pos_target - self.dof_pos)
                           - self.d_gains * self.dof_vel)
            else:
                torques = (self.p_gains * (self.joint_pos_target - self.dof_pos)
                           - self.d_gains * self.dof_vel)

            # scale the output
            torques = torques * self.motor_strengths
        elif control_type == "P_factors":
            if self.cfg.domain_rand.randomize_lag_timesteps:
                prev_action = self.lag_buffer[:, 1:, :].clone()
                self.lag_buffer[
                    :, :-1, :] = prev_action  # To copy the historical images (except the last one) back to self.image_buf
                self.lag_buffer[
                    :, -1, :] = actions_scaled  # To replace the current image with the last image from self.image_buf
                index = random.randint(0, self.cfg.domain_rand.added_lag_timesteps)
                self.joint_pos_target = self.lag_buffer[:, index, :] + self.default_dof_pos
            else:
                self.joint_pos_target = actions_scaled + self.default_dof_pos
            self.joint_pos_target = torch.clip(self.joint_pos_target, self.dof_pos_limits[:, 0],
                                               self.dof_pos_limits[:, 1])

            torques = (self.p_gains * (self.joint_pos_target - self.dof_pos + self.motor_offsets)
                       - self.d_gains * self.dof_vel)

            # scale the output
            torques = torques * self.motor_strengths


        elif control_type == "V":
            torques = (
                    self.p_gains * (actions_scaled - self.dof_vel)
                    - self.d_gains * (self.dof_vel - self.last_dof_vel) / self.sim_params.dt
            )
        elif control_type == "T":
            torques = actions_scaled
        else:
            raise NameError(f"Unknown controller type: {control_type}")

        return torch.clip(torques, -self.torque_limits, self.torque_limits)
        # return torch.clip(torques, -0.9 * self.torque_limits, 0.9 * self.torque_limits)
