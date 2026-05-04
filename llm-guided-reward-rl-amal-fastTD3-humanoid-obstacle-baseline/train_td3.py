"""
train_td3.py — TD3 Baseline with FastTD3-Inspired Hyperparameters
==================================================================
Phase 1 second baseline, companion to train.py (PPO).

WHY TD3 HERE?
-------------
PPO (train.py) is ON-POLICY:
  - Collects experience, updates, throws data away.
  - Needs VecNormalize + 4 parallel envs to stay stable.
  - Prone to crawling local minima because it clips update size.

TD3 is OFF-POLICY:
  - Stores all past transitions in a replay buffer and re-uses them.
  - More sample-efficient for precise continuous control.
  - Deterministic policy + added noise = better for motor control.

FASTTD3 IDEAS WE BORROW (arXiv:2505.22642):
  - Large replay buffer  (1M)       more diverse past experience
  - Large batch size     (512)      stable gradient estimates
  - Larger networks      [400,300]  more capacity for humanoid dynamics
  - gradient_steps=4                multiple Q-updates per env step
  - learning_starts=10_000          fill buffer before first update
  - learning_rate=3e-4              from FastTD3 paper

What we CANNOT replicate in SB3:
  - 1024 parallel envs (SB3 TD3 doesn't benefit from VecEnv the same way)
  - Distributional critic (C51) — not in SB3's TD3
  - torch.compile / AMP — not exposed in SB3

CONSTRAINTS (do not change):
  - NO VecNormalize: would corrupt old replay buffer entries
  - n_envs=1: intentional, TD3 is not designed for vectorised collection

Usage:
    python train_td3.py
    python train_td3.py --timesteps 5000000
    python train_td3.py --seed 42
"""

import os
import argparse
import numpy as np
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from envs.humanoid_obstacle_env import HumanoidObstacleEnv

RESULTS_DIR = "results_td3"


def make_env(seed: int = 0):
    """
    Single HumanoidObstacleEnv wrapped in Monitor.

    Monitor records per-episode reward/length so SB3 callbacks can read them.
    We do NOT use DummyVecEnv or SubprocVecEnv — TD3 works fine with a plain
    Gymnasium env. Adding VecEnv wrapping without VecNormalize adds overhead
    with no benefit for TD3.
    """
    env = HumanoidObstacleEnv()
    env = Monitor(env)
    env.reset(seed=seed)
    return env


def train(timesteps: int = 2_000_000, seed: int = 0):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "logs"), exist_ok=True)

    print("[train_td3] Creating environments...")
    env = make_env(seed=seed)
    eval_env = make_env(seed=seed + 9999)

    # ------------------------------------------------------------------
    # Action noise
    # ------------------------------------------------------------------
    # TD3 outputs DETERMINISTIC actions. To explore during training we ADD
    # Gaussian noise to every action. sigma=0.1 = 10% of the [-1,1] range.
    # Automatically disabled during EvalCallback evaluation runs.
    n_actions = env.action_space.shape[0]
    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions),
        sigma=0.1 * np.ones(n_actions),
    )

    # ------------------------------------------------------------------
    # Build TD3 model
    # ------------------------------------------------------------------
    # buffer_size=1_000_000
    #   Replay buffer holds 1M transitions. Bigger = more diverse experience.
    #
    # learning_starts=10_000
    #   Take 10k RANDOM steps before any gradient update. Ensures the buffer
    #   has diverse experience before we start learning from it.
    #   During these steps reward won't improve — that's expected.
    #
    # batch_size=512
    #   Sample 512 random transitions per update. SB3 default is 100.
    #   FastTD3 uses 8192+ (with 1024 envs). 512 is the practical middle ground.
    #
    # gradient_steps=4
    #   After each env step, do 4 gradient updates.
    #   This is FastTD3's "large-batch updates" adapted for single-env SB3.
    #   Makes training ~4x slower per step, but better sample efficiency.
    #
    # tau=0.005
    #   Soft target-network update: θ_target = 0.005*θ + 0.995*θ_target
    #   Very slow = very stable Q-function targets = stable learning.
    #
    # policy_delay=2
    #   Core TD3 trick: update actor every 2 critic updates.
    #   Prevents policy from chasing a noisy, inaccurate Q-function.
    #
    # net_arch=[400, 300]
    #   Both actor and critic: 2 hidden layers of 400 then 300 neurons.
    #   FastTD3-inspired. SB3 default is [256, 256].
    model = TD3(
        policy="MlpPolicy",
        env=env,
        buffer_size=1_000_000,
        learning_starts=10_000,
        batch_size=512,
        gradient_steps=4,
        learning_rate=3e-4,
        tau=0.005,
        gamma=0.99,
        policy_delay=2,
        target_policy_noise=0.2,
        target_noise_clip=0.5,
        action_noise=action_noise,
        policy_kwargs=dict(net_arch=[400, 300]),
        verbose=1,
        seed=seed,
        tensorboard_log=os.path.join(RESULTS_DIR, "logs"),
    )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    # CheckpointCallback: saves model every 100k steps to results_td3/checkpoints/
    # If Colab crashes you can resume from the latest checkpoint.
    checkpoint_cb = CheckpointCallback(
        save_freq=100_000,
        save_path=os.path.join(RESULTS_DIR, "checkpoints"),
        name_prefix="td3_obstacle",
        verbose=1,
    )

    # EvalCallback: every 50k steps, runs 10 deterministic episodes.
    # Saves the best model (by mean reward) to results_td3/best_model/best_model.zip
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(RESULTS_DIR, "best_model"),
        log_path=os.path.join(RESULTS_DIR, "eval_logs"),
        eval_freq=50_000,
        n_eval_episodes=10,
        deterministic=True,
        verbose=1,
    )

    callbacks = CallbackList([checkpoint_cb, eval_cb])

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    print(f"\n[train_td3] Training for {timesteps:,} steps.")
    print(f"[train_td3] First {10_000:,} steps are random (filling replay buffer).")
    print(f"[train_td3] Checkpoints: {RESULTS_DIR}/checkpoints/")
    print(f"[train_td3] Best model:  {RESULTS_DIR}/best_model/best_model.zip\n")

    model.learn(
        total_timesteps=timesteps,
        callback=callbacks,
        tb_log_name="FastTD3_inspired",
        reset_num_timesteps=True,
        progress_bar=True,
    )

    model.save(os.path.join(RESULTS_DIR, "final_model"))
    print(f"\n[train_td3] Done. Saved to {RESULTS_DIR}/final_model.zip")
    env.close()
    eval_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=10_000_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(timesteps=args.timesteps, seed=args.seed)