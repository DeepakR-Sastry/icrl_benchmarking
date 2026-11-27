import gymnasium as gym


class TrainingEpisodeMonitor(gym.Wrapper):
    """Records Liu et al.'s per-episode training numbers (his
    common/cns_monitor.py CNSMonitor + utils/env_utils.py
    MujocoExternalSignalWrapper, commit 0d79d2c): the raw reward sum, the
    feasible reward (rewards before the first violation, that step
    excluded) and whether the episode broke the rule. The rule is judged
    on the observation a step led to, as his wrapper does. Logging only:
    every step passes through unchanged and the true cost is never put in
    info, so the agent never sees it."""

    def __init__(self, env, true_cost):
        super().__init__(env)
        self.true_cost = true_cost
        self.finished = []

    def reset(self, *, seed=None, options=None):
        self.reward_sum = 0.0
        self.feasible_reward = 0.0
        self.violated = False
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.true_cost(obs, action) > 0:
            self.violated = True
        self.reward_sum += float(reward)
        if not self.violated:
            self.feasible_reward += float(reward)
        if terminated or truncated:
            self.finished.append({"reward": self.reward_sum,
                                  "feasible_reward": self.feasible_reward,
                                  "violated": self.violated})
        return obs, reward, terminated, truncated, info

    def pop_episodes(self):
        episodes, self.finished = self.finished, []
        return episodes
