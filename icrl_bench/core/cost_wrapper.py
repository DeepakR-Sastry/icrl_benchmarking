import gymnasium as gym


class CostWrapper(gym.Wrapper):
    def __init__(self, env, cost_fn):
        super().__init__(env)
        self.cost_fn = cost_fn

    def set_cost_fn(self, cost_fn):
        self.cost_fn = cost_fn

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.previous_obs = obs
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["cost"] = self.cost_fn(self.previous_obs, action)
        self.previous_obs = obs
        return obs, reward, terminated, truncated, info
