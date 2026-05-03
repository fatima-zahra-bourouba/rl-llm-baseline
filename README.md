# LLM-Guided Reward RL — Humanoid Obstacle Jump

A two-phase project implementing the [EUREKA](https://arxiv.org/abs/2310.12931) approach for automatic reward design.
A humanoid agent must navigate and jump over a static obstacle in a custom MuJoCo environment.

## Project Structure

```
llm-guided-reward-rl/
├── envs/
│ ├── init.py
│ └── humanoid_obstacle_env.py # Custom Gymnasium env with obstacle
├── assets/
│ └── humanoid_obstacle.xml # MuJoCo XML with injected obstacle geom
├── rewards/
│ ├── init.py
│ └── baseline.py # Documents reward components
├── utils/
│ ├── init.py
│ └── callbacks.py # Custom SB3 callbacks for obstacle metrics
├── results/ # Saved models and training logs
├── train.py # Launch PPO training
├── evaluate.py # Evaluate saved model, print metrics
├── render.py # Visualize agent behavior
└── requirements.txt
```

## Phase 1 — Baseline

Pure Deep RL agent (PPO) trained on the custom obstacle environment with no LLM guidance.
The goal is to establish a performance benchmark before introducing LLM-designed rewards in Phase 2.

### Environment

- **Base**: Humanoid-v4 (MuJoCo via Gymnasium)
- **Modification**: Static box obstacle injected into the MuJoCo XML at x=3.0m
- **Obstacle size**: 0.1m deep × 1.0m wide × 0.5m tall
- **Observation space**: 398-dimensional continuous (position, velocity, contact forces)
- **Action space**: 17-dimensional continuous (joint torques)

### Reward Function

Built on top of the standard Humanoid-v4 reward:

| Component        | Description                                                |
| ---------------- | ---------------------------------------------------------- |
| `healthy_reward` | +5.0 per timestep alive (from parent)                      |
| `forward_reward` | +1.25 × forward velocity (from parent)                     |
| `ctrl_cost`      | −0.1 × sum(action²) (from parent)                          |
| `r_jump`         | +4.0 × (COM height − 1.2) when within 1.2m of obstacle     |
| `r_clearance`    | +20.0 one-time bonus for clearing obstacle without contact |
| `r_contact`      | −2.0 per timestep of contact with obstacle                 |

### Baseline Results

Training: PPO, 5,000,000 steps.

| Metric                      | Value           |
| --------------------------- | --------------- |
| Mean episode reward (± std) | 770.81 ± 251.00 |
| Obstacle clear rate         | 0.0%            |
| Obstacle contact rate       | 0.0%            |
| Mean COM height             | 0.250m          |

**Interpretation**: the agent learns partial locomotion but never reaches or clears the obstacle.
COM height of 0.25m indicates the agent did not learn stable upright walking.
Clear rate of 0% after 5M steps establishes the performance floor for Phase 2.
This result directly motivates the EUREKA phase — hand-crafted sparse rewards are insufficient
for this task, and LLM-generated dense reward shaping is needed.

## Installation

```bash
# Python 3.10 recommended
python3.10 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## Usage

### Train from scratch

```bash
python train.py
```

Outputs saved to `results/`: model checkpoint, VecNormalize stats, TensorBoard logs.

### Monitor training

```bash
tensorboard --logdir results/logs
```

Then open `http://localhost:6006`.

### Evaluate saved model

```bash
python evaluate.py
```

Runs 20 episodes and prints reward, clear rate, contact rate, COM height.

### Render agent behavior

```bash
python render.py
```

Opens the MuJoCo viewer and runs 3 episodes visually.
Requires a trained model in `results/final_model.zip` and `results/vecnormalize.pkl`.

## References

- [EUREKA: Human-Level Reward Design via Coding Large Language Models](https://arxiv.org/abs/2310.12931)
- [Stable Baselines3 Documentation](https://stable-baselines3.readthedocs.io/)
- [Gymnasium MuJoCo Environments](https://gymnasium.farama.org/environments/mujoco/humanoid/)
