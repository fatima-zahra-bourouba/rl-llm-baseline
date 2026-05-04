"""
render_td3.py — Render Trained TD3 Agent
=========================================
Opens MuJoCo viewer for N episodes.
On Colab (headless): use --record to save an MP4 instead.

Usage:
    python render_td3.py                    # 3 episodes, live viewer
    python render_td3.py --episodes 5
    python render_td3.py --model_path results_td3/best_model/best_model.zip
    python render_td3.py --record           # save MP4 (Colab-safe)

Colab setup for --record:
    !pip install imageio imageio-ffmpeg --quiet

WHAT TO WATCH FOR:
    ✓  Agent stands upright (COM ~1.3m), walks forward steadily
    ✓  Agent slows near x=3.0 and lifts legs
    ✓  Agent clears box and keeps walking
    ✗  Agent falls immediately → reward shaping issue
    ✗  Agent crawls → same local minimum as PPO Phase 1
"""

import os
import argparse
import time
import numpy as np
from stable_baselines3 import TD3
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from envs.humanoid_obstacle_env import HumanoidObstacleEnv

RESULTS_DIR = "results_td3"
DEFAULT_MODEL = os.path.join(RESULTS_DIR, "final_model.zip")


def render_episodes(model_path: str, n_episodes: int = 3, record: bool = False):
    path = model_path if model_path.endswith(".zip") else model_path + ".zip"
    if not os.path.exists(path):
        print(f"[render_td3] ERROR: model not found at {path}")
        return

    print(f"[render_td3] Loading: {path}")
    model = TD3.load(path)

    render_mode = "rgb_array" if record else "human"

    # HumanoidObstacleEnv.__init__ passes **kwargs down to MujocoEnv,
    # which accepts render_mode as a keyword argument.
    env = HumanoidObstacleEnv(render_mode=render_mode)

    writer = None
    if record:
        try:
            import imageio
            video_path = os.path.join(RESULTS_DIR, "render_td3.mp4")
            writer = imageio.get_writer(video_path, fps=30)
            print(f"[render_td3] Recording to: {video_path}")
        except ImportError:
            print("[render_td3] ERROR: pip install imageio imageio-ffmpeg")
            env.close()
            return
    else:
        print("[render_td3] Opening MuJoCo viewer. Close window or Ctrl+C to stop.\n")

    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        total_reward = 0.0
        step_count = 0
        print(f"[render_td3] Episode {ep+1}/{n_episodes} ...")

        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward
            step_count += 1

            if record:
                frame = env.render()
                if frame is not None:
                    writer.append_data(frame)
            else:
                # render_mode="human" auto-renders each step in Gymnasium >= 0.26
                # The sleep keeps it watchable at roughly real-time speed
                time.sleep(0.01)

        print(
            f"[render_td3] Ep {ep+1} done — "
            f"reward={total_reward:.2f}  steps={step_count}  "
            f"max_x={info.get('com_x', 0.0):.2f}m  "
            f"cleared={info.get('obstacle_cleared', False)}"
        )

    env.close()
    if writer is not None:
        writer.close()
        print(f"\n[render_td3] Video saved to: {RESULTS_DIR}/render_td3.mp4")
    else:
        print("\n[render_td3] Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument(
        "--record",
        action="store_true",
        default=False,
        help="Record to MP4 instead of live viewer (needed on Colab/headless)"
    )
    args = parser.parse_args()
    render_episodes(
        model_path=args.model_path,
        n_episodes=args.episodes,
        record=args.record,
    )