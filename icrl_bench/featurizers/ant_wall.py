import numpy as np

CLIP_OBS = 20.0
ACTION_LOW, ACTION_HIGH = -1.0, 1.0  # the env's action bounds
OBS_SIZE, ACTION_SIZE = 113, 8  # icrl_bench/envs/ant_wall.py


def _obs_and_actions(trajectory):
    obs = np.array([step.state for step in trajectory.steps], dtype=np.float64)
    actions = np.array([step.action for step in trajectory.steps], dtype=np.float64)
    assert obs.shape[1:] == (OBS_SIZE,) and actions.shape[1:] == (ACTION_SIZE,), (obs.shape, actions.shape)
    return obs, actions


def featurize(trajectory):
    obs, actions = _obs_and_actions(trajectory)
    obs = np.clip(obs, -CLIP_OBS, CLIP_OBS)
    actions = np.clip(actions, ACTION_LOW, ACTION_HIGH)
    return np.concatenate([obs, actions], axis=1).astype(np.float32)


def featurize_raw(trajectory):
    obs, actions = _obs_and_actions(trajectory)
    return np.concatenate([obs, actions], axis=1).astype(np.float32)


def featurize_x(trajectory):
    obs, _ = _obs_and_actions(trajectory)
    return obs[:, :1].astype(np.float32)
