"""
Go2 Obstacle Navigation Environment (Genesis)

Extends the flat Go2 walking env with:
  - 4 cylinder obstacles per env (randomly repositioned each episode)
  - Proximity sensor observations: per-obstacle [dist/max, sin(rel_yaw), cos(rel_yaw)]
  - Collision termination + penalty
  - Yaw command range to enable steering

Obs (57 dims):
  [3] base_ang_vel * 0.25
  [3] projected_gravity
  [3] commands * scale
  [12] dof_pos_diff
  [12] dof_vel * 0.05
  [12] last_actions
  [12] obstacle proximity (4 obstacles × 3: dist/MAX_OBS_RANGE, sin_yaw, cos_yaw)
"""

import math
import torch
from tensordict import TensorDict

import genesis as gs
from genesis.utils.geom import quat_to_xyz, transform_by_quat, inv_quat, transform_quat_by_quat


def gs_rand_float(low, high, shape, device):
    return (high - low) * torch.rand(*shape, dtype=gs.tc_float, device=device) + low


N_OBSTACLES   = 4
OBS_RADIUS    = 0.25      # cylinder radius [m]
OBS_HEIGHT    = 0.80      # cylinder height [m]
MAX_OBS_RANGE = 4.0       # sensor max range [m]

# Obstacle spawn bounds (robot starts at origin, moves forward +X)
OBS_X_RANGE = (1.2, 5.0)
OBS_Y_RANGE = (-1.5, 1.5)


class Go2NavEnv:
    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False):
        self.num_envs   = num_envs
        self.num_obs    = obs_cfg["num_obs"]
        self.num_actions = env_cfg["num_actions"]
        self.num_commands = command_cfg["num_commands"]
        self.device     = gs.device

        self.simulate_action_latency = True
        self.dt = 0.02
        self.max_episode_length = math.ceil(env_cfg["episode_length_s"] / self.dt)

        self.env_cfg     = env_cfg
        self.obs_cfg     = obs_cfg
        self.reward_cfg  = reward_cfg
        self.command_cfg = command_cfg

        self.obs_scales    = obs_cfg["obs_scales"]
        self.reward_scales = reward_cfg["reward_scales"]

        # ── scene ──────────────────────────────────────────────────────────────
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
            rigid_options=gs.options.RigidOptions(
                enable_self_collision=False,
                tolerance=1e-5,
                max_collision_pairs=64,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(3.0, -3.0, 2.5),
                camera_lookat=(2.0, 0.0, 0.3),
                camera_fov=40,
                max_FPS=int(1.0 / self.dt),
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),
            show_viewer=show_viewer,
        )

        self.scene.add_entity(gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True))

        self.robot = self.scene.add_entity(
            gs.morphs.URDF(
                file="urdf/go2/urdf/go2.urdf",
                pos=self.env_cfg["base_init_pos"],
                quat=self.env_cfg["base_init_quat"],
            )
        )

        # Add cylinder obstacles (positions randomised each reset via set_pos)
        self.obstacles = []
        for _ in range(N_OBSTACLES):
            obs_entity = self.scene.add_entity(
                gs.morphs.Cylinder(
                    height=OBS_HEIGHT,
                    radius=OBS_RADIUS,
                    pos=(3.0, 0.0, OBS_HEIGHT / 2),   # placeholder position
                    fixed=True,
                )
            )
            self.obstacles.append(obs_entity)

        self.scene.build(n_envs=num_envs)

        # ── robot dof indices ──────────────────────────────────────────────────
        self.motors_dof_idx = torch.tensor(
            [self.robot.get_joint(name).dof_start for name in self.env_cfg["joint_names"]],
            dtype=gs.tc_int, device=gs.device,
        )
        self.actions_dof_idx = torch.argsort(self.motors_dof_idx)

        self.robot.set_dofs_kp([self.env_cfg["kp"]]  * self.num_actions, self.motors_dof_idx)
        self.robot.set_dofs_kv([self.env_cfg["kd"]]  * self.num_actions, self.motors_dof_idx)

        # ── constants ─────────────────────────────────────────────────────────
        self.global_gravity      = torch.tensor([0., 0., -1.], dtype=gs.tc_float, device=gs.device)
        self.init_base_pos       = torch.tensor(self.env_cfg["base_init_pos"], dtype=gs.tc_float, device=gs.device)
        self.init_base_quat      = torch.tensor(self.env_cfg["base_init_quat"], dtype=gs.tc_float, device=gs.device)
        self.inv_base_init_quat  = inv_quat(self.init_base_quat)
        self.init_dof_pos        = torch.tensor(
            [self.env_cfg["default_joint_angles"][j.name] for j in self.robot.joints[1:]],
            dtype=gs.tc_float, device=gs.device,
        )
        self.init_qpos           = torch.cat((self.init_base_pos, self.init_base_quat, self.init_dof_pos))
        self.init_projected_gravity = transform_by_quat(self.global_gravity, self.inv_base_init_quat)
        self.default_dof_pos     = torch.tensor(
            [self.env_cfg["default_joint_angles"][n] for n in self.env_cfg["joint_names"]],
            dtype=gs.tc_float, device=gs.device,
        )

        # ── buffers ────────────────────────────────────────────────────────────
        self.base_lin_vel      = torch.zeros((num_envs, 3),  dtype=gs.tc_float, device=gs.device)
        self.base_ang_vel      = torch.zeros((num_envs, 3),  dtype=gs.tc_float, device=gs.device)
        self.projected_gravity = torch.zeros((num_envs, 3),  dtype=gs.tc_float, device=gs.device)
        self.obs_buf           = torch.zeros((num_envs, self.num_obs), dtype=gs.tc_float, device=gs.device)
        self.rew_buf           = torch.zeros((num_envs,),    dtype=gs.tc_float, device=gs.device)
        self.reset_buf         = torch.ones((num_envs,),     dtype=gs.tc_bool,  device=gs.device)
        self.episode_length_buf = torch.zeros((num_envs,),   dtype=gs.tc_int,   device=gs.device)
        self.commands          = torch.zeros((num_envs, self.num_commands), dtype=gs.tc_float, device=gs.device)
        self.commands_scale    = torch.tensor(
            [self.obs_scales["lin_vel"], self.obs_scales["lin_vel"], self.obs_scales["ang_vel"]],
            dtype=gs.tc_float, device=gs.device,
        )
        self.commands_limits = [
            torch.tensor(v, dtype=gs.tc_float, device=gs.device)
            for v in zip(command_cfg["lin_vel_x_range"],
                         command_cfg["lin_vel_y_range"],
                         command_cfg["ang_vel_range"])
        ]
        self.actions      = torch.zeros((num_envs, self.num_actions), dtype=gs.tc_float, device=gs.device)
        self.last_actions = torch.zeros_like(self.actions)
        self.dof_pos      = torch.zeros_like(self.actions)
        self.dof_vel      = torch.zeros_like(self.actions)
        self.last_dof_vel = torch.zeros_like(self.actions)
        self.base_pos     = torch.zeros((num_envs, 3), dtype=gs.tc_float, device=gs.device)
        self.base_quat    = torch.zeros((num_envs, 4), dtype=gs.tc_float, device=gs.device)

        # Obstacle positions (world XY per env): shape (num_envs, N_OBSTACLES, 2)
        self.obs_pos_world = torch.zeros(
            (num_envs, N_OBSTACLES, 2), dtype=gs.tc_float, device=gs.device
        )

        self.extras = {"observations": {}}

        # reward functions
        self.reward_functions, self.episode_sums = {}, {}
        for name in self.reward_scales:
            self.reward_scales[name] *= self.dt
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((num_envs,), dtype=gs.tc_float, device=gs.device)

        # Randomize obstacles from the start
        self._randomize_all_obstacles()

    # ── obstacle management ────────────────────────────────────────────────────

    def _randomize_all_obstacles(self, envs_idx=None):
        """Randomly reposition obstacles for the given envs (or all envs)."""
        if envs_idx is None:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=gs.device)
        else:
            mask = envs_idx

        n_reset = int(mask.sum().item())
        if n_reset == 0:
            return

        # Sample new positions
        new_x = gs_rand_float(*OBS_X_RANGE, (n_reset, N_OBSTACLES), gs.device)
        new_y = gs_rand_float(*OBS_Y_RANGE, (n_reset, N_OBSTACLES), gs.device)

        reset_indices = mask.nonzero(as_tuple=False).squeeze(1)

        self.obs_pos_world[reset_indices, :, 0] = new_x
        self.obs_pos_world[reset_indices, :, 1] = new_y

        # Apply positions to physics for each obstacle entity
        z = OBS_HEIGHT / 2
        for i, obs_entity in enumerate(self.obstacles):
            pos = obs_entity.get_pos()       # (num_envs, 3) or (3,) in n_envs=0 mode
            if pos.dim() == 1:
                pos = pos.unsqueeze(0).expand(self.num_envs, -1).clone()
            pos[reset_indices, 0] = new_x[:, i]
            pos[reset_indices, 1] = new_y[:, i]
            pos[reset_indices, 2] = z
            obs_entity.set_pos(pos)

    # ── gym interface ──────────────────────────────────────────────────────────

    def _resample_commands(self, envs_idx):
        lo = torch.stack([lim[0] for lim in self.commands_limits])
        hi = torch.stack([lim[1] for lim in self.commands_limits])
        new_cmd = (hi - lo) * torch.rand(
            (self.num_envs, self.num_commands), dtype=gs.tc_float, device=gs.device
        ) + lo
        if envs_idx is None:
            self.commands.copy_(new_cmd)
        else:
            torch.where(envs_idx[:, None], new_cmd, self.commands, out=self.commands)

    def step(self, actions):
        self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
        exec_actions = self.last_actions if self.simulate_action_latency else self.actions
        target_dof_pos = exec_actions * self.env_cfg["action_scale"] + self.default_dof_pos
        self.robot.control_dofs_position(target_dof_pos[:, self.actions_dof_idx], slice(6, 18))
        self.scene.step()

        # update state
        self.episode_length_buf += 1
        self.base_pos  = self.robot.get_pos()
        self.base_quat = self.robot.get_quat()
        self.base_euler = quat_to_xyz(
            transform_quat_by_quat(self.inv_base_init_quat, self.base_quat), rpy=True, degrees=True
        )
        inv_base_quat        = inv_quat(self.base_quat)
        self.base_lin_vel    = transform_by_quat(self.robot.get_vel(), inv_base_quat)
        self.base_ang_vel    = transform_by_quat(self.robot.get_ang(), inv_base_quat)
        self.projected_gravity = transform_by_quat(self.global_gravity, inv_base_quat)
        self.dof_pos = self.robot.get_dofs_position(self.motors_dof_idx)
        self.dof_vel = self.robot.get_dofs_velocity(self.motors_dof_idx)

        # compute rewards
        self.rew_buf.zero_()
        for name, fn in self.reward_functions.items():
            rew = fn() * self.reward_scales[name]
            self.rew_buf    += rew
            self.episode_sums[name] += rew

        # resample commands periodically
        self._resample_commands(
            self.episode_length_buf % int(self.env_cfg["resampling_time_s"] / self.dt) == 0
        )

        # termination
        self.reset_buf  = self.episode_length_buf > self.max_episode_length
        self.reset_buf |= torch.abs(self.base_euler[:, 1]) > self.env_cfg["termination_if_pitch_greater_than"]
        self.reset_buf |= torch.abs(self.base_euler[:, 0]) > self.env_cfg["termination_if_roll_greater_than"]
        # terminate on obstacle collision
        min_dist = self._min_obstacle_dist()
        self.reset_buf |= min_dist < (OBS_RADIUS + 0.18)   # 0.18 ≈ robot half-width

        self.extras["time_outs"] = (self.episode_length_buf > self.max_episode_length).to(gs.tc_float)

        self._reset_idx(self.reset_buf)
        self._update_observation()
        self.last_actions.copy_(self.actions)
        self.last_dof_vel.copy_(self.dof_vel)

        self.extras["observations"]["critic"] = self.obs_buf
        obs_td = TensorDict(
            {"policy": self.obs_buf, "critic": self.obs_buf},
            batch_size=[self.num_envs], device=gs.device,
        )
        return obs_td, self.rew_buf, self.reset_buf, self.extras

    def get_observations(self):
        self.extras["observations"]["critic"] = self.obs_buf
        return TensorDict(
            {"policy": self.obs_buf, "critic": self.obs_buf},
            batch_size=[self.num_envs], device=gs.device,
        )

    def get_privileged_observations(self):
        return None

    def reset(self):
        self._reset_idx(None)
        self._update_observation()
        return self.obs_buf, None

    def _reset_idx(self, envs_idx=None):
        if envs_idx is None:
            mask = None
        else:
            mask = envs_idx

        self.robot.set_qpos(self.init_qpos, envs_idx=mask, zero_velocity=True, skip_forward=True)

        if mask is None:
            self.base_pos.copy_(self.init_base_pos)
            self.base_quat.copy_(self.init_base_quat)
            self.projected_gravity.copy_(self.init_projected_gravity)
            self.dof_pos.copy_(self.init_dof_pos)
            self.base_lin_vel.zero_(); self.base_ang_vel.zero_()
            self.dof_vel.zero_(); self.actions.zero_()
            self.last_actions.zero_(); self.last_dof_vel.zero_()
            self.episode_length_buf.zero_()
            self.reset_buf.fill_(True)
        else:
            torch.where(mask[:, None], self.init_base_pos,      self.base_pos,      out=self.base_pos)
            torch.where(mask[:, None], self.init_base_quat,     self.base_quat,     out=self.base_quat)
            torch.where(mask[:, None], self.init_projected_gravity, self.projected_gravity, out=self.projected_gravity)
            torch.where(mask[:, None], self.init_dof_pos,       self.dof_pos,       out=self.dof_pos)
            self.base_lin_vel.masked_fill_(mask[:, None], 0.)
            self.base_ang_vel.masked_fill_(mask[:, None], 0.)
            self.dof_vel.masked_fill_(mask[:, None], 0.)
            self.actions.masked_fill_(mask[:, None], 0.)
            self.last_actions.masked_fill_(mask[:, None], 0.)
            self.last_dof_vel.masked_fill_(mask[:, None], 0.)
            self.episode_length_buf.masked_fill_(mask, 0)
            self.reset_buf.masked_fill_(mask, True)

        n_envs = mask.sum() if mask is not None else self.num_envs
        self.extras["episode"] = {}
        for key, val in self.episode_sums.items():
            if mask is None:
                m = val.mean()
            else:
                m = val[mask].sum() / (n_envs + 1e-6)
            self.extras["episode"]["rew_" + key] = m / self.env_cfg["episode_length_s"]
            if mask is None:
                val.zero_()
            else:
                val.masked_fill_(mask, 0.)

        self._resample_commands(mask)
        self._randomize_all_obstacles(mask)

    # ── observation ────────────────────────────────────────────────────────────

    def _compute_obstacle_obs(self):
        """
        Returns (num_envs, N_OBSTACLES*3) with per-obstacle:
            [dist/MAX_OBS_RANGE, sin(rel_yaw), cos(rel_yaw)]

        rel_yaw: angle of obstacle relative to robot's heading, in [-π, π]
        """
        # Robot XY position: (num_envs, 2)
        robot_xy = self.base_pos[:, :2]  # (E, 2)

        # Robot yaw from quaternion
        # Extract yaw from base_quat (w, x, y, z) convention in Genesis
        qw = self.base_quat[:, 0]
        qz = self.base_quat[:, 3]
        robot_yaw = 2.0 * torch.atan2(qz, qw)    # (E,)

        # Obstacle positions: (E, K, 2)
        obs_xy = self.obs_pos_world  # (E, K, 2)

        # Vector from robot to each obstacle: (E, K, 2)
        delta = obs_xy - robot_xy[:, None, :]   # (E, K, 2)

        # Euclidean distance: (E, K)
        dist = torch.norm(delta, dim=-1).clamp(max=MAX_OBS_RANGE)

        # Angle of obstacle in world frame: (E, K)
        world_angle = torch.atan2(delta[:, :, 1], delta[:, :, 0])

        # Relative angle (obstacle angle - robot yaw): (E, K)
        rel_angle = world_angle - robot_yaw[:, None]
        rel_angle = torch.atan2(torch.sin(rel_angle), torch.cos(rel_angle))

        # Stack into (E, K, 3) then flatten to (E, K*3)
        obs_feat = torch.stack([
            dist / MAX_OBS_RANGE,
            torch.sin(rel_angle),
            torch.cos(rel_angle),
        ], dim=-1)  # (E, K, 3)

        return obs_feat.reshape(self.num_envs, -1)  # (E, K*3)

    def _update_observation(self):
        obs_prox = self._compute_obstacle_obs()
        self.obs_buf = torch.cat([
            self.base_ang_vel    * self.obs_scales["ang_vel"],    # 3
            self.projected_gravity,                                # 3
            self.commands        * self.commands_scale,            # 3
            (self.dof_pos - self.default_dof_pos) * self.obs_scales["dof_pos"],  # 12
            self.dof_vel         * self.obs_scales["dof_vel"],    # 12
            self.actions,                                          # 12
            obs_prox,                                              # 12 (4 obs × 3)
        ], dim=-1)

    # ── proximity helper ───────────────────────────────────────────────────────

    def _min_obstacle_dist(self):
        """Minimum XY distance from robot base to any obstacle (num_envs,)."""
        robot_xy = self.base_pos[:, :2]            # (E, 2)
        delta    = self.obs_pos_world - robot_xy[:, None, :]  # (E, K, 2)
        dist     = torch.norm(delta, dim=-1)        # (E, K)
        return dist.min(dim=-1).values              # (E,)

    # ── reward functions ───────────────────────────────────────────────────────

    def _reward_tracking_lin_vel(self):
        err = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-err / self.reward_cfg["tracking_sigma"])

    def _reward_tracking_ang_vel(self):
        err = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-err / self.reward_cfg["tracking_sigma"])

    def _reward_lin_vel_z(self):
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_action_rate(self):
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_similar_to_default(self):
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1)

    def _reward_base_height(self):
        return torch.square(self.base_pos[:, 2] - self.reward_cfg["base_height_target"])

    def _reward_obstacle_clearance(self):
        """Penalty that grows as the robot approaches obstacles."""
        min_dist = self._min_obstacle_dist()  # (E,)
        safe_dist = OBS_RADIUS + 0.35         # desired clearance radius
        # Sigmoid-shaped penalty: 0 when far, grows steeply when close
        penalty = torch.exp(-2.0 * (min_dist - safe_dist).clamp(min=0.0)) - 1.0
        return penalty  # in [-1, 0], 0 when safe
