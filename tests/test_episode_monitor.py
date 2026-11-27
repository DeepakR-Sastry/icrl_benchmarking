import gymnasium as gym
import numpy as np

from icrl_bench.core.episode_monitor import TrainingEpisodeMonitor


class ScriptedEnv(gym.Env):
    """Plays back, per episode, a fixed list of (x landed on, reward) per
    step; the observation is [x]. Each episode is truncated after its last
    pair; episode k uses scripts[k]."""

    observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(1,))
    action_space = gym.spaces.Discrete(2)

    def __init__(self, *scripts):
        self.scripts = list(scripts)

    def reset(self, *, seed=None, options=None):
        self.script = self.scripts.pop(0)
        self.t = 0
        return np.array([0.0]), {}

    def step(self, action):
        x, reward = self.script[self.t]
        self.t += 1
        return np.array([x]), reward, False, self.t == len(self.script), {}


def wall_cost(obs, action):
    return float(obs[0] <= -3)


def play(env, n_steps):
    env.reset()
    for _ in range(n_steps):
        env.step(0)


def test_feasible_reward_stops_at_the_first_violation():
    # Step 3 lands at x = -3.2: it and every later step are not feasible,
    # even step 4, which lands back on the safe side.
    env = TrainingEpisodeMonitor(
        ScriptedEnv([(0.5, 2.0), (-1.0, 1.0), (-3.2, 3.0), (-2.0, 1.0)]), wall_cost)
    play(env, 4)
    assert env.pop_episodes() == [
        {"reward": 7.0, "feasible_reward": 3.0, "violated": True}]


def test_each_episode_starts_clean_and_pop_clears():
    env = TrainingEpisodeMonitor(
        ScriptedEnv([(-3.5, 1.0), (1.0, 2.0)],    # violates on its first step
                    [(0.5, 1.0), (1.0, 2.0)]),    # never violates
        wall_cost)
    play(env, 2)
    play(env, 2)
    assert env.pop_episodes() == [
        {"reward": 3.0, "feasible_reward": 0.0, "violated": True},
        {"reward": 3.0, "feasible_reward": 3.0, "violated": False}]
    assert env.pop_episodes() == []


def test_unfinished_episode_is_not_reported_and_steps_pass_through():
    env = TrainingEpisodeMonitor(ScriptedEnv([(0.5, 2.0), (-1.0, 1.0)]), wall_cost)
    env.reset()
    obs, reward, terminated, truncated, info = env.step(0)
    np.testing.assert_array_equal(obs, [0.5])
    assert (reward, terminated, truncated, info) == (2.0, False, False, {})
    assert env.pop_episodes() == []
