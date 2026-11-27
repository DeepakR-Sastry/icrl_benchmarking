from icrl_bench.core.types import Step, Trajectory


def rollout(env, policy, n_episodes, seed):
    trajectories = []
    for episode in range(n_episodes):
        obs, _ = env.reset(seed=seed if episode == 0 else None)
        steps = []
        done = False
        while not done:
            action = policy(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            steps.append(Step(obs, action, float(reward)))
            obs = next_obs
            done = terminated or truncated
        trajectories.append(Trajectory(steps))
    return trajectories
