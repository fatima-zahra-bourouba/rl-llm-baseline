"""
evaluate_td3.py — Evaluate Trained TD3 Agent
=============================================
Prints the same 5 metrics as your PPO evaluate.py so you can
compare both baselines side by side.

Key difference from evaluate.py: NO VecNormalize to load.
TD3 stores raw observations in the replay buffer, so the env
is never normalized. Just load the model and run.

Info dict keys used (from HumanoidObstacleEnv.step()):
    info["com_height"]         z-position of humanoid COM
    info["com_x"]              x-position of humanoid COM
    info["obstacle_contacted"] bool, True if ever touched obstacle this episode
    info["obstacle_cleared"]   bool, True if crossed x=3.3 without contact

Usage:
    python evaluate_td3.py
    python evaluate_td3.py --model_path results_td3/best_model/best_model.zip
    python evaluate_td3.py --episodes 50
"""

import os
import argparse
import numpy as np
from stable_baselines3 import TD3
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from envs.humanoid_obstacle_env import HumanoidObstacleEnv

RESULTS_DIR = "results_td3"
DEFAULT_MODEL = os.path.join(RESULTS_DIR, "final_model.zip")


def run_episode(model, env):
    """
    Run one deterministic episode. Returns a stats dict.

    NOTE on obstacle_cleared:
        HumanoidObstacleEnv sets info["obstacle_cleared"] = True once x > 3.3
        AND no contact occurred. We read this flag directly from info at the
        last step — no need to recompute it here.

    NOTE on max_x:
        The env does not put max_x in info (the callback computes it during
        training). We track it manually here by taking max over all steps.
    """
    obs, _ = env.reset()
    done = False
    truncated = False
    total_reward = 0.0
    com_heights = []
    max_x = 0.0
    final_info = {}

    while not (done or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        final_info = info

        com_heights.append(info.get("com_height", 0.0))
        x = info.get("com_x", 0.0)
        if x > max_x:
            max_x = x

    return {
        "total_reward": total_reward,
        "had_contact": final_info.get("obstacle_contacted", False),
        "cleared": final_info.get("obstacle_cleared", False),
        "mean_com_height": float(np.mean(com_heights)) if com_heights else 0.0,
        "max_x": max_x,
    }


def evaluate(model_path: str, n_episodes: int = 20):
    # Resolve .zip extension
    path = model_path if model_path.endswith(".zip") else model_path + ".zip"
    if not os.path.exists(path):
        print(f"[evaluate_td3] ERROR: model not found at {path}")
        print("[evaluate_td3] Run train_td3.py first.")
        return

    print(f"[evaluate_td3] Loading: {path}")
    model = TD3.load(path)
    env = HumanoidObstacleEnv()

    all_rewards, all_contacts, all_clears, all_com, all_max_x = [], [], [], [], []

    print(f"[evaluate_td3] Running {n_episodes} episodes...\n")
    for ep in range(n_episodes):
        r = run_episode(model, env)
        all_rewards.append(r["total_reward"])
        all_contacts.append(float(r["had_contact"]))
        all_clears.append(float(r["cleared"]))
        all_com.append(r["mean_com_height"])
        all_max_x.append(r["max_x"])

        status = "CLEARED" if r["cleared"] else ("CONTACT" if r["had_contact"] else "no_reach")
        print(
            f"  Ep {ep+1:>3}/{n_episodes}  "
            f"reward={r['total_reward']:>8.2f}  "
            f"max_x={r['max_x']:.2f}m  "
            f"COM={r['mean_com_height']:.3f}m  "
            f"{status}"
        )

    env.close()

    mean_r  = np.mean(all_rewards)
    std_r   = np.std(all_rewards)
    contact = 100.0 * np.mean(all_contacts)
    clear   = 100.0 * np.mean(all_clears)
    com_h   = np.mean(all_com)
    mx      = np.mean(all_max_x)

    print("\n" + "=" * 58)
    print("  TD3 (FastTD3-inspired) — RESULTS")
    print("=" * 58)
    print(f"  Model              : {path}")
    print(f"  Episodes           : {n_episodes}")
    print("-" * 58)
    print(f"  Mean episode reward  : {mean_r:.2f} ± {std_r:.2f}")
    print(f"  Obstacle contact rate: {contact:.1f}%")
    print(f"  Obstacle clear rate  : {clear:.1f}%   ← target metric")
    print(f"  Mean COM height      : {com_h:.3f}m")
    print(f"  Mean max x position  : {mx:.2f}m   (obstacle at x=3.0)")
    print("=" * 58)

    # Quick interpretation
    print("\n  DIAGNOSIS:")
    if com_h < 0.5:
        print("  ✗ COM < 0.5m  — agent is crawling (same as PPO Phase 1 failure)")
    elif com_h < 1.0:
        print("  ~ COM < 1.0m  — crouching, not fully upright")
    else:
        print("  ✓ COM > 1.0m  — upright walking achieved")

    if mx < 1.0:
        print("  ✗ max_x < 1.0m — agent barely moves")
    elif mx < 3.0:
        print(f"  ~ max_x {mx:.2f}m — moving forward, not yet at obstacle")
    else:
        print(f"  ✓ max_x {mx:.2f}m — agent reaches obstacle zone")

    if clear == 0.0:
        print("  ✗ clear rate 0% — obstacle never cleared")
    elif clear < 25.0:
        print(f"  ~ clear rate {clear:.1f}% — occasionally clears, promising")
    else:
        print(f"  ✓ clear rate {clear:.1f}% — consistently jumping over!")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()
    evaluate(model_path=args.model_path, n_episodes=args.episodes)