"""
Train Go2 obstacle navigation policy with Genesis + RSL-RL PPO.

Usage:
    cd /home/walle/genesis_go2
    conda activate isaac_rl
    python go2_nav_train.py -B 4096 --max_iterations 1000
    python go2_nav_train.py -B 4096 --max_iterations 1000 --resume  # continue training
"""

import argparse
import os
import pickle
import shutil

from rsl_rl.runners import OnPolicyRunner
import genesis as gs

from go2_nav_env import Go2NavEnv, N_OBSTACLES


def get_train_cfg(exp_name, max_iterations):
    return {
        "algorithm": {
            "class_name": "PPO",
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": 0.01,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": 0.001,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "schedule": "adaptive",
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
        },
        "init_member_classes": {},
        "policy": {
            "activation": "elu",
            "actor_hidden_dims": [512, 256, 128],
            "critic_hidden_dims": [512, 256, 128],
            "init_noise_std": 1.0,
            "class_name": "ActorCritic",
        },
        "runner": {
            "checkpoint": -1,
            "experiment_name": exp_name,
            "load_run": -1,
            "log_interval": 1,
            "max_iterations": max_iterations,
            "record_interval": -1,
            "resume": False,
            "resume_path": None,
            "run_name": "",
        },
        "runner_class_name": "OnPolicyRunner",
        "num_steps_per_env": 24,
        "save_interval": 50,
        "empirical_normalization": None,
        "seed": 1,
        "obs_groups": {"policy": ["policy"], "critic": ["critic"]},
    }


def get_cfgs():
    env_cfg = {
        "num_actions": 12,
        "default_joint_angles": {
            "FL_hip_joint":    0.0,
            "FR_hip_joint":    0.0,
            "RL_hip_joint":    0.0,
            "RR_hip_joint":    0.0,
            "FL_thigh_joint":  0.8,
            "FR_thigh_joint":  0.8,
            "RL_thigh_joint":  1.0,
            "RR_thigh_joint":  1.0,
            "FL_calf_joint":  -1.5,
            "FR_calf_joint":  -1.5,
            "RL_calf_joint":  -1.5,
            "RR_calf_joint":  -1.5,
        },
        "joint_names": [
            "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
            "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
            "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
            "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
        ],
        "kp": 20.0,
        "kd": 0.5,
        "termination_if_roll_greater_than":  10,  # degrees
        "termination_if_pitch_greater_than": 10,
        "base_init_pos":  [0.0, 0.0, 0.42],
        "base_init_quat": [1.0, 0.0, 0.0, 0.0],
        "episode_length_s": 20.0,
        "resampling_time_s": 4.0,
        "action_scale": 0.25,
        "simulate_action_latency": True,
        "clip_actions": 100.0,
    }

    # 45 proprioception + 12 obstacle proximity (4 obs × 3)
    obs_cfg = {
        "num_obs": 45 + N_OBSTACLES * 3,   # = 57
        "obs_scales": {
            "lin_vel": 2.0,
            "ang_vel": 0.25,
            "dof_pos": 1.0,
            "dof_vel": 0.05,
        },
    }

    reward_cfg = {
        "tracking_sigma": 0.25,
        "base_height_target": 0.3,
        "reward_scales": {
            "tracking_lin_vel":   1.0,
            "tracking_ang_vel":   0.2,
            "lin_vel_z":         -1.0,
            "base_height":       -50.0,
            "action_rate":       -0.005,
            "similar_to_default": -0.1,
            "obstacle_clearance": -2.0,   # penalty when near obstacle
        },
    }

    # Allow yaw commands for steering around obstacles
    command_cfg = {
        "num_commands": 3,
        "lin_vel_x_range": [0.5, 0.5],    # constant forward speed
        "lin_vel_y_range": [0.0, 0.0],
        "ang_vel_range":   [-0.6, 0.6],   # enable turning
    }

    return env_cfg, obs_cfg, reward_cfg, command_cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name",       default="go2-nav-obstacle")
    parser.add_argument("-B", "--num_envs",  type=int, default=4096)
    parser.add_argument("--max_iterations",  type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    gs.init(backend=gs.gpu, precision="32", logging_level="warning", performance_mode=True)

    log_dir = f"logs/{args.exp_name}"
    env_cfg, obs_cfg, reward_cfg, command_cfg = get_cfgs()
    train_cfg = get_train_cfg(args.exp_name, args.max_iterations)

    if not args.resume:
        if os.path.exists(log_dir):
            shutil.rmtree(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    pickle.dump(
        [env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg],
        open(f"{log_dir}/cfgs.pkl", "wb"),
    )

    env = Go2NavEnv(
        num_envs=args.num_envs,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
    )

    runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)

    if args.resume:
        # load latest checkpoint
        import glob
        ckpts = sorted(glob.glob(f"{log_dir}/model_*.pt"))
        if ckpts:
            print(f"[resume] loading {ckpts[-1]}")
            runner.load(ckpts[-1])

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main()
