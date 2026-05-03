# render.py  — put this in your project root
import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from envs.humanoid_obstacle_env import HumanoidObstacleEnv

RESULTS_DIR = "results"

# Load env with render mode
env = HumanoidObstacleEnv(render_mode="human")
vec_env = DummyVecEnv([lambda: env])
vec_env = VecNormalize.load(
    os.path.join(RESULTS_DIR, "vecnormalize.pkl"), vec_env
)
vec_env.training = False
vec_env.norm_reward = False

model = PPO.load(os.path.join(RESULTS_DIR, "final_model"), env=vec_env)

# Run 3 episodes visually
for ep in range(3):
    obs = vec_env.reset()
    done = False
    total_reward = 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = vec_env.step(action)
        total_reward += reward[0]
        vec_env.envs[0].render()
    print(f"Episode {ep+1} reward: {total_reward:.1f}")

vec_env.close()