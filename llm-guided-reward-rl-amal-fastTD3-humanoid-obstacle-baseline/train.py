"""
train.py — Launch baseline PPO training on HumanoidObstacleEnv.

Usage:
    python train.py

Outputs (all in results/):
    - tensorboard logs   → results/logs/
    - model checkpoints  → results/checkpoints/
    - final model        → results/final_model.zip
    - VecNormalize stats → results/vecnormalize.pkl
"""

import os
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList

# Register our custom env so make_vec_env can find it
from envs.humanoid_obstacle_env import HumanoidObstacleEnv
from utils.callbacks import ObstacleMetricsCallback


# ------------------------------------------------------------------
# Config — change these without touching the code below
# ------------------------------------------------------------------
TOTAL_TIMESTEPS = 5_000_000   # ~5M is enough for a meaningful baseline
N_ENVS = 4                    # parallel envs; increase if you have more CPU
CHECKPOINT_FREQ = 500_000     # save model every N steps
RESULTS_DIR = "results"
LOG_DIR = os.path.join(RESULTS_DIR, "logs")
CHECKPOINT_DIR = os.path.join(RESULTS_DIR, "checkpoints")

# PPO hyperparameters (SB3 defaults are reasonable for humanoid)
PPO_KWARGS = dict(
    n_steps=2048,          # steps collected per env per update
    batch_size=64,         # minibatch size
    n_epochs=10,           # epochs per update
    gamma=0.99,            # discount factor
    gae_lambda=0.95,       # GAE parameter
    clip_range=0.2,        # PPO clip epsilon
    ent_coef=0.0,          # entropy bonus (0 = pure exploitation)
    vf_coef=0.5,           # value function loss weight
    learning_rate=3e-4,
    verbose=1,
    tensorboard_log=LOG_DIR,
)


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # --- Build vectorized, normalized environment ---
    # make_vec_env creates N_ENVS copies running in parallel
    # VecNormalize normalizes observations and rewards — critical for humanoid
    vec_env = make_vec_env(
        HumanoidObstacleEnv,
        n_envs=N_ENVS,
    )
    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
    )

    # --- Build PPO model ---
    model = PPO("MlpPolicy", vec_env, **PPO_KWARGS)

    # --- Build callbacks ---
    checkpoint_cb = CheckpointCallback(
        save_freq=max(CHECKPOINT_FREQ // N_ENVS, 1),
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_humanoid_obstacle",
        save_vecnormalize=True,    # also saves normalization stats
    )
    metrics_cb = ObstacleMetricsCallback()
    callbacks = CallbackList([checkpoint_cb, metrics_cb])

    # --- Train ---
    print(f"Starting training for {TOTAL_TIMESTEPS:,} timesteps...")
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=callbacks,
        progress_bar=True,
    )

    # --- Save final model and normalization stats ---
    model.save(os.path.join(RESULTS_DIR, "final_model"))
    vec_env.save(os.path.join(RESULTS_DIR, "vecnormalize.pkl"))
    print("Training complete. Model saved to results/")


if __name__ == "__main__":
    main()