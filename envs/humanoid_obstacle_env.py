import numpy as np
import gymnasium as gym
from gymnasium.envs.mujoco.humanoid_v4 import HumanoidEnv
import os
import numpy as np
from gymnasium.spaces import Box
from gymnasium.envs.mujoco.humanoid_v4 import DEFAULT_CAMERA_CONFIG
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium import utils


class HumanoidObstacleEnv(HumanoidEnv):
    """
    Custom Humanoid environment with a static obstacle.
    
    Inherits everything from HumanoidEnv (observation space, 
    action space, physics) and only overrides:
      - __init__: points to our custom XML
      - step: adds obstacle-aware reward shaping
      - _get_obs: optionally append obstacle distance to obs
    """

    def __init__(self, **kwargs):
        xml_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "assets",
            "humanoid_obstacle.xml"
        )

        # Episode tracking
        self.obstacle_contacted = False
        self.obstacle_cleared = False
        self._prev_x = 0.0

        # Copy HumanoidEnv defaults manually
        self._forward_reward_weight = 1.25
        self._ctrl_cost_weight = 0.1
        self._healthy_reward = 5.0
        self._terminate_when_unhealthy = True
        self._healthy_z_range = (1.0, 2.0)
        self._reset_noise_scale = 1e-2
        self._exclude_current_positions_from_observation = True

        observation_space = Box(
            low=-np.inf, high=np.inf, shape=(398,), dtype=np.float64
        )

        # Call EzPickle and MujocoEnv directly, bypassing HumanoidEnv.__init__
        # so we can inject our own xml_path
        utils.EzPickle.__init__(self, **kwargs)
        MujocoEnv.__init__(
            self,
            xml_path,       # <-- our custom XML instead of "humanoid.xml"
            5,
            observation_space=observation_space,
            default_camera_config=DEFAULT_CAMERA_CONFIG,
            **kwargs,
        )
    
    # ------------------------------------------------------------------
    # Core step override
    # ------------------------------------------------------------------
    def step(self, action):
        """
        Calls the parent step, then reshapes the reward based on:
          1. Whether the humanoid contacted the obstacle (penalty)
          2. Whether the humanoid has cleared the obstacle (bonus)
          3. Height of center of mass during jump (encourages jumping)
        """
        obs, reward, terminated, truncated, info = super().step(action)

        # Current humanoid center-of-mass position
        com_pos = self.data.subtree_com[1]  # [x, y, z] of humanoid COM
        x_pos = com_pos[0]
        z_pos = com_pos[2]                  # height

        # --- Obstacle contact penalty ---
        # Check if any contact involves the obstacle geom
        obstacle_contact = self._check_obstacle_contact()
        if obstacle_contact:
            self.obstacle_contacted = True
            reward -= 5.0          # penalty per timestep of contact

        # --- Jump bonus ---
        # Encourage getting COM above obstacle height (0.5m) near obstacle
        obstacle_x = 3.0           # must match XML pos
        near_obstacle = abs(x_pos - obstacle_x) < 1.0  # within 1m of obstacle
        if near_obstacle and z_pos > 0.5:
            reward += 2.0 * (z_pos - 0.5)  # proportional to how high they get

        # --- Clearance bonus (one-time) ---
        # Once humanoid passes x=3.3 (obstacle width is 0.1, center at 3.0)
        if x_pos > 3.3 and not self.obstacle_cleared:
            self.obstacle_cleared = True
            if not self.obstacle_contacted:
                reward += 50.0     # big one-time bonus for clean clearance

        # Store extra info for our metrics callback
        info["obstacle_contacted"] = self.obstacle_contacted
        info["obstacle_cleared"] = self.obstacle_cleared
        info["com_height"] = float(z_pos)
        info["com_x"] = float(x_pos)

        self._prev_x = x_pos
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        """Reset episode-level obstacle tracking flags."""
        self.obstacle_contacted = False
        self.obstacle_cleared = False
        self._prev_x = 0.0
        return super().reset(**kwargs)

    # ------------------------------------------------------------------
    # Helper: check if obstacle is in active contacts
    # ------------------------------------------------------------------
    def _check_obstacle_contact(self):
        """
        Iterates over MuJoCo's active contacts and returns True
        if the obstacle geom is involved in any of them.
        
        self.data.contact is the array of active contacts.
        self.model.geom_name2id maps geom name -> integer ID.
        """
        try:
            obstacle_id = self.model.geom("obstacle_geom").id
        except Exception:
            return False  # geom not found, skip

        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            # Each contact stores two geom IDs
            if contact.geom1 == obstacle_id or contact.geom2 == obstacle_id:
                return True
        return False