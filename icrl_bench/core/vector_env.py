from gymnasium.vector import AutoresetMode, SyncVectorEnv
from gymnasium.wrappers import RecordEpisodeStatistics

from icrl_bench.core.cost_wrapper import CostWrapper
from icrl_bench.core.episode_monitor import TrainingEpisodeMonitor


def make_vector_env(make_env, n_envs, cost_fn, monitor_cost=None):
    """n_envs copies of CostWrapper(RecordEpisodeStatistics(env), cost_fn).
    monitor_cost (a true cost, logging only): also put a
    TrainingEpisodeMonitor between the two, read with
    envs.call("pop_episodes")."""

    def make_copy():
        env = RecordEpisodeStatistics(make_env())
        if monitor_cost is not None:
            env = TrainingEpisodeMonitor(env, monitor_cost)
        return CostWrapper(env, cost_fn)

    return SyncVectorEnv([make_copy for _ in range(n_envs)],
                         autoreset_mode=AutoresetMode.SAME_STEP)
