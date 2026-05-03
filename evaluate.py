"""
evaluate.py — Load a trained model and evaluate it.

Usage:
    python evaluate.py

Prints a summary table of:
  - Mean episode reward
  - Obstacle contact rate
  - Obstacle clear rate
  - Mean COM height
"""

import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.env_util import make_vec_env

from envs.humanoid_obstacle_env import HumanoidObstacleEnv

RESULTS_DIR = "results"
N_EVAL_EPISODES = 20


def evaluate():
    # Load env with saved normalization stats
    vec_env = make_vec_env(HumanoidObstacleEnv, n_envs=1)
    vec_env = VecNormalize.load(
        os.path.join(RESULTS_DIR, "vecnormalize.pkl"), vec_env
    )
    vec_env.training = False       # don't update running stats during eval
    vec_env.norm_reward = False    # return raw rewards for interpretability

    # Load model
    model = PPO.load(
        os.path.join(RESULTS_DIR, "final_model"),
        env=vec_env
    )

    # --- Run episodes ---
    episode_rewards = []
    episode_contacts = []
    episode_clears = []
    episode_heights = []

    obs = vec_env.reset()
    ep_reward = 0.0
    ep_heights = []
    completed = 0

    while completed < N_EVAL_EPISODES:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = vec_env.step(action)

        ep_reward += reward[0]
        if "com_height" in info[0]:
            ep_heights.append(info[0]["com_height"])

        if done[0]:
            episode_rewards.append(ep_reward)
            episode_contacts.append(float(info[0].get("obstacle_contacted", False)))
            episode_clears.append(float(info[0].get("obstacle_cleared", False)))
            episode_heights.append(np.mean(ep_heights) if ep_heights else 0.0)
            ep_reward = 0.0
            ep_heights = []
            completed += 1
            print(f"Episode {completed}/{N_EVAL_EPISODES} done")

    # --- Print summary ---
    print("\n========== BASELINE RESULTS ==========")
    print(f"Mean episode reward  : {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Obstacle contact rate: {np.mean(episode_contacts)*100:.1f}%")
    print(f"Obstacle clear rate  : {np.mean(episode_clears)*100:.1f}%")
    print(f"Mean COM height      : {np.mean(episode_heights):.3f} m")
    print("=======================================\n")

    vec_env.close()


if __name__ == "__main__":
    evaluate()