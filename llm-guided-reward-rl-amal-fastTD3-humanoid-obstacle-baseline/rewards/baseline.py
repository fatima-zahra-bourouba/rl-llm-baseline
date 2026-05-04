"""
Baseline reward function.
This is the hand-crafted reward used for the pure RL baseline.
Phase 2 will replace this with an LLM-generated version.

Note: currently the reward logic lives inside the env's step() method.
This file documents the reward components for the report.
"""

REWARD_COMPONENTS = {
    "healthy_reward": "5.0 per timestep while alive",
    "forward_reward": "1.25 * forward_velocity",
    "ctrl_cost": "-0.1 * sum(action^2)",
    "obstacle_contact_penalty": "-5.0 per timestep of contact with obstacle",
    "jump_height_bonus": "+2.0 * (com_height - 0.5) when near obstacle and airborne",
    "clearance_bonus": "+50.0 one-time if obstacle cleared without contact",
}