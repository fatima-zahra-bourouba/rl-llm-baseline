import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class ObstacleMetricsCallback(BaseCallback):
    """
    Logs per-episode obstacle metrics to TensorBoard:
      - obstacle/contact_rate    : fraction of episodes with any obstacle touch
      - obstacle/clear_rate      : fraction of episodes with clean clearance
      - obstacle/mean_com_height : avg COM height (proxy for upright posture)
      - obstacle/mean_max_x      : avg furthest x reached (proxy for progress)
    
    Logs every 10 completed episodes across all parallel envs.
    """

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self._episode_contacts = []
        self._episode_clears = []
        self._episode_heights = []
        self._episode_max_x = []
        self._current_heights = {}   # per-env height accumulator

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        for i, (info, done) in enumerate(zip(infos, dones)):
            # Accumulate height every step, keyed by env index
            if "com_height" in info:
                if i not in self._current_heights:
                    self._current_heights[i] = []
                self._current_heights[i].append(info["com_height"])

            if done:
                self._episode_contacts.append(
                    float(info.get("obstacle_contacted", False))
                )
                self._episode_clears.append(
                    float(info.get("obstacle_cleared", False))
                )
                self._episode_max_x.append(
                    float(info.get("max_x", 0.0))
                )
                heights = self._current_heights.get(i, [])
                if heights:
                    self._episode_heights.append(np.mean(heights))
                self._current_heights[i] = []

                # Log every 10 completed episodes
                if len(self._episode_contacts) >= 10:
                    self.logger.record("obstacle/contact_rate",
                                       np.mean(self._episode_contacts))
                    self.logger.record("obstacle/clear_rate",
                                       np.mean(self._episode_clears))
                    self.logger.record("obstacle/mean_max_x",
                                       np.mean(self._episode_max_x))
                    self.logger.record("obstacle/mean_com_height",
                                       np.mean(self._episode_heights)
                                       if self._episode_heights else 0.0)
                    # Reset accumulators
                    self._episode_contacts = []
                    self._episode_clears = []
                    self._episode_heights = []
                    self._episode_max_x = []

        return True