"""Compare our MCE-ICRL pieces (icrl_bench/methods/mce_icrl.py) with Baert's
own code (~/refs/baert_mcicrl, commit 4ab36b7, mce_icrl/cost_network.py),
on his gridworld, HalfCheetah and Ant settings and expert piles.

His code runs only in his venv (Python 3.8, torch 1.5), ours only in ours,
so this script has two halves that pass numbers through .npz files. Run it
from our venv; it starts his half itself with his venv's Python, from his
run folder (~/refs/baert_runs: his configs' expert paths are relative to
it). This file is kept Python-3.8-readable for that reason, and each half
imports only its own code.

Part 1 — starting networks and cost (piece 5a): his mce_icrl/train.py
L36-147 in his order, up to CostNetwork(...), with his config for the env
(run seeds 0 and 7):
his starting encoder / decoder weights (the same for every seed: bug (12),
docs/methods.md §7), θ, his θ floor, and his cost_function on the env's
whole expert pile. Our half saves his weights as
expert_data/<env>_baert_cn_init.npz (the method's init_weights) and
compares our cost on the same pile (his pairing pile, featurized).

Part 2 — pre-training (piece 5b): from his starting weights, his
train_phi_on_rec on len(expert) random-action episodes from his train env +
the expert steps (his order), his config's batch size, lr, lr decay and
n_iters (quirk (G)); 1 epoch, then the full epoch count, each after
torch.manual_seed(2024). Also checks torch.randperm gives the same
shuffles in his torch 1.5 and ours.

Part 3 — backward step (piece 5c): his CostNetwork.train twice in a row
(rounds 0 and 1: the encoder's lr decays), from his starting weights, the
random-action episodes of part 2 as nominal data, np.random.seed(77);
ours with quirks (B) and (C) on.

Usage: python scripts/compare_baert_mce.py [--part 1|2|3] [--envs gw hc ant]
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

HIS_REPO = Path("~/refs/baert_mcicrl").expanduser()
HIS_RUNS = Path("~/refs/baert_runs").expanduser()
HIS_PYTHON = Path("~/refs/baert_venv/bin/python").expanduser()
# His venv's run recipe (docs/decisions.md 2026-12-05, MCE-ICRL step 4a).
HIS_ENV = {"PYTHONPATH": ":".join(str(HIS_REPO / p) for p in ["", "stable_baselines3", "custom_envs", "utils"]),
           "LD_LIBRARY_PATH": str(Path("~/.mujoco/mujoco210/bin").expanduser()) + ":/usr/lib/nvidia",
           "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "CUDA_VISIBLE_DEVICES": "", "WANDB_MODE": "offline"}
REPO = Path(__file__).resolve().parents[1]
# env -> (his MCE-ICRL config, our pile with his pairing, our featurizer)
ENVS = {"gw": ("gridworld_stoch.json", "gw_baert.pkl", "baert_grid_world"),
        "hc": ("cheetah.json", "hc_baert.pkl", "half_cheetah_with_pos"),
        "ant": ("ant.json", "ant_baert.pkl", "ant_wall")}


# ---------------------------------------------------------------- his half
def his_config(env, seed):
    d = json.load(open(HIS_REPO / "mce_icrl/config" / ENVS[env][0]))
    d.update(seed=seed, save_dir=tempfile.mkdtemp(), env_config_path=None, stoch_rate=0.0)
    d.setdefault("cn_feature_dims", 64)        # his parser default
    d.setdefault("cn_theta_initial_value", 1.0)
    return types.SimpleNamespace(**d)


def his_cost_network(env, seed):
    """His train.py L36-147 in order, up to CostNetwork(...); returns it, the
    config, the expert arrays and his train env."""
    import gym
    import torch
    from stable_baselines3 import PPOLagrangian
    from utils import environment as env_utils, ppo_lag as ppo_lag_utils
    from mce_icrl.cost_network import CostNetwork

    config = his_config(env, int(seed))
    # train.py L40-66, L80-94, L112-147 (the lr schedules don't matter here).
    train_env = env_utils.make_env(env_id=config.train_env_id, task=config.task, config=config,
                                   save_dir=config.save_dir, seed=config.seed, eval=False,
                                   use_cost_wrapper=True, reward_gamma=config.reward_gamma,
                                   cost_gamma=config.cost_gamma)
    env_utils.make_env(env_id=config.train_env_id, task=config.task, config=config, save_dir=None,
                       seed=0, eval=True, use_cost_wrapper=False,
                       normalize_obs=not config.dont_normalize_obs)
    env_utils.make_env(env_id=config.eval_env_id, task=config.task, config=config, save_dir=None,
                       seed=0, eval=True, use_cost_wrapper=False,
                       normalize_obs=not config.dont_normalize_obs)
    discrete = isinstance(train_env.action_space, gym.spaces.Discrete)
    (expert_obs, expert_acs), _ = ppo_lag_utils.load_expert_data(
        config.expert_path, config.expert_rollouts, False)
    PPOLagrangian.load(os.path.join(config.expert_path, "files/expert_model.zip"), device="cpu")
    obs_dim = train_env.observation_space.shape[0]
    acs_dim = train_env.action_space.n if discrete else train_env.action_space.shape[0]
    cn = CostNetwork(obs_dim=obs_dim, acs_dim=acs_dim, feature_dims=config.cn_feature_dims,
                     hidden_sizes=config.cn_layers, batch_size=config.cn_batch_size,
                     lr_phi_rec_schedule=lambda x: 1e-3, lr_phi_fm_schedule=lambda x: 1e-3,
                     lr_theta=config.cn_lr_theta, theta_init=config.cn_theta_initial_value,
                     expert_obs=expert_obs, expert_acs=expert_acs, is_discrete=discrete,
                     device="cpu", use_sa_ae=True, train_sa_ae=config.cn_train_sa_ae,
                     clip_obs=config.clip_obs)
    lr_rec = lambda x: (config.anneal_cn_lr_phi_rec_by_factor ** (config.n_iters * (1 - x))
                        * config.cn_lr_phi_rec)                 # train.py L113-114
    cn.lr_phi_rec_schedule = lr_rec
    for group in cn.phi_rec_optimizer.param_groups:              # as built with it (L111-112)
        group["lr"] = lr_rec(1)
    return cn, config, expert_obs, expert_acs, discrete, train_env


def his_weights(cn):
    return {"w/" + name.replace("sa_autoencoder.", ""): p.detach().numpy().copy()
            for name, p in cn.named_parameters() if name != "theta"}


def his_part1(env, out, seed):
    cn, config, expert_obs, expert_acs, discrete, train_env = his_cost_network(env, seed)
    floor = np.log(max(np.exp(cn.clamp_theta_at) - 1, 1e-8))  # train() L200-201
    np.savez(out, theta=cn.theta.detach().numpy(), floor=floor,
             cost=cn.cost_function(expert_obs, expert_acs),
             feature_dims=config.cn_feature_dims, hidden=np.array(config.cn_layers),
             theta_init=float(config.cn_theta_initial_value), **his_weights(cn))
    train_env.close()


def his_random_episodes(config):
    """len(expert) episodes of uniformly random actions in his train env
    (seeded 5), observation the action was chosen on."""
    import gym
    single = gym.make(config.train_env_id)
    single.seed(5)
    single.action_space.seed(5)
    nominal_obs, nominal_acs, lengths = [], [], []
    for _ in range(config.expert_rollouts):
        obs, done, n = single.reset(), False, 0
        while not done:
            action = single.action_space.sample()
            nominal_obs.append(obs)
            nominal_acs.append(action)
            obs, _, done, _ = single.step(action)
            n += 1
        lengths.append(n)
    return np.array(nominal_obs, dtype=np.float64), np.array(nominal_acs), lengths


def his_part3(env, out, seed):
    """Two backward steps in a row (rounds 0 and 1: CostNetwork.train with
    his current_progress_remaining 1 - round / n_iters), from his starting
    weights, on the random-action episodes as nominal data, after
    np.random.seed(77)."""
    cn, config, expert_obs, expert_acs, discrete, train_env = his_cost_network(env, seed)
    lr_fm = lambda x: (config.anneal_cn_lr_phi_fm_by_factor ** (config.n_iters * (1 - x))
                       * config.cn_lr_phi_fm)                   # train.py L116-117
    cn.lr_phi_fm_schedule = lr_fm
    for group in cn.phi_fm_optimizer.param_groups:
        group["lr"] = lr_fm(1)
    nominal_obs, nominal_acs, lengths = his_random_episodes(config)
    np.random.seed(77)
    results = {}
    for round_ in range(2):
        metrics = cn.train(config.backward_iters, nominal_obs, nominal_acs, np.array(lengths),
                           1 - float(round_) / float(config.n_iters), None, None)
        results.update({"r%d/%s" % (round_, k): v for k, v in his_weights(cn).items()})
        results["r%d/theta" % round_] = cn.theta.detach().numpy().copy()
        results.update({"r%d/m/%s" % (round_, k): v for k, v in metrics.items()})
        results["r%d/lr" % round_] = cn.phi_fm_optimizer.param_groups[0]["lr"]
    np.savez(out, nominal_obs=nominal_obs, nominal_acs=nominal_acs, lengths=lengths,
             backward_iters=config.backward_iters, theta_lr=config.cn_lr_theta,
             encoder_lr=config.cn_lr_phi_fm, decay=config.anneal_cn_lr_phi_fm_by_factor,
             batch=config.cn_batch_size, **results)
    train_env.close()


def his_part2(env, out, seed):
    """Pre-training (train_phi_on_rec) from his starting weights, on random-
    action episodes ("nominal", len(expert) of them, his train env's
    observations) + the expert steps, his order (train.py L217-225): 1 epoch,
    then from the start again for his config's full epoch count."""
    import gym
    import torch
    cn, config, expert_obs, expert_acs, discrete, train_env = his_cost_network(env, seed)
    start = {k: v.clone() for k, v in cn.state_dict().items()}
    nominal_obs, nominal_acs, lengths = his_random_episodes(config)
    obs = np.concatenate((nominal_obs, expert_obs), axis=0)
    acs = np.concatenate((nominal_acs, expert_acs), axis=0)
    torch.manual_seed(2024)
    perm = torch.randperm(len(obs)).numpy()
    results = {}
    for tag, epochs in [("one", 1), ("two", 2), ("full", config.cn_phi_warmup_iters)]:
        cn.load_state_dict(start)
        cn.phi_rec_optimizer = cn.optimizer_class(cn.sa_autoencoder.parameters(),
                                                  lr=cn.lr_phi_rec_schedule(1), **cn.optimizer_kwargs)
        torch.manual_seed(2024)
        cn.train_phi_on_rec(obs, acs, epochs, None, None)
        results.update({tag + "/" + k: v for k, v in his_weights(cn).items()})
        results[tag + "/lr_last"] = cn.phi_rec_optimizer.param_groups[0]["lr"]
        with torch.no_grad():                         # error on all the data, summed in float64
            x = cn.prepare_data(obs, acs)
            results[tag + "/mse"] = float(((cn.decode(cn.encode(x)) - x).double() ** 2).mean())
    np.savez(out, nominal_obs=nominal_obs, nominal_acs=nominal_acs, lengths=lengths, perm=perm,
             epochs=config.cn_phi_warmup_iters, lr=config.cn_lr_phi_rec,
             decay=config.anneal_cn_lr_phi_rec_by_factor, n_iters=config.n_iters,
             batch=config.cn_batch_size, **results)
    train_env.close()


# ---------------------------------------------------------------- our half
def run_his(part, env, out, seed=0):
    env_vars = dict(os.environ, **HIS_ENV)
    subprocess.run([str(HIS_PYTHON), "-W", "ignore", __file__, "--his-half", str(part), env, out,
                    str(seed)],
                   cwd=HIS_RUNS, env=env_vars, check=True, stdout=subprocess.DEVNULL)


def our_part1(env, his, his_seed7):
    from icrl_bench.data.piles import load_pile
    from icrl_bench.methods.mce_icrl import MCEICRL, MCEICRLSettings
    from icrl_bench.registry import FEATURIZERS

    _, pile, featurizer = ENVS[env]
    init_file = REPO / "expert_data" / f"{env}_baert_cn_init.npz"
    np.savez(init_file, **{k[2:]: his[k] for k in his.files if k.startswith("w/")})
    trajectories, _ = load_pile(REPO / "expert_data" / pile)
    features = np.concatenate([FEATURIZERS[featurizer](t) for t in trajectories])
    settings = MCEICRLSettings(feature_dims=int(his["feature_dims"]),
                               hidden_sizes=tuple(int(h) for h in his["hidden"]),
                               theta_init=float(his["theta_init"]), lambda_floor_bug=True,
                               init_weights=str(init_file))
    ours = MCEICRL(features.shape[1], settings)
    cost = ours.cost(features)
    print(f"{env}: init file {init_file.name}; θ equal: "
          f"{np.array_equal(ours.theta.detach().numpy(), his['theta'])}; "
          f"floor ours {ours.theta_floor:.6f} his {float(his['floor']):.6f}; "
          f"cost on {len(cost)} expert steps: mean {cost.mean():.4f} (his {his['cost'].mean():.4f}), "
          f"max |difference| {np.abs(cost - his['cost']).max():.2e}")
    same = all(np.array_equal(his[k], his_seed7[k]) for k in his.files if k.startswith("w/"))
    print(f"{env}: bug (12) — his starting weights under seed 7 = under seed 0: {same}")


def our_part2(env, his):
    import torch
    from icrl_bench.core.types import Step, Trajectory
    from icrl_bench.data.piles import load_pile
    from icrl_bench.methods.mce_icrl import MCEICRL, MCEICRLSettings
    from icrl_bench.registry import FEATURIZERS

    _, pile, featurizer = ENVS[env]
    featurize = FEATURIZERS[featurizer]
    expert, _ = load_pile(REPO / "expert_data" / pile)
    ends = np.cumsum(his["lengths"])
    nominal = [Trajectory([Step(o, a, None) for o, a in zip(his["nominal_obs"][e - n:e],
                                                            his["nominal_acs"][e - n:e])])
               for n, e in zip(his["lengths"], ends)]
    data = [featurize(t) for t in nominal] + [featurize(t) for t in expert]
    torch.manual_seed(2024)
    same_perm = np.array_equal(torch.randperm(sum(len(d) for d in data)).numpy(), his["perm"])
    print(f"{env}: torch.randperm under the same seed, his torch 1.5 = ours: {same_perm}")
    init = his_init_settings(env)
    for tag, epochs in [("one", 1), ("two", 2), ("full", int(his["epochs"]))]:
        settings = MCEICRLSettings(**init, batch_size=int(his["batch"]), pretrain_epochs=epochs,
                                   pretrain_lr=float(his["lr"]), pretrain_lr_decay=float(his["decay"]),
                                   pretrain_decay_horizon=int(his["n_iters"]))
        ours = MCEICRL(data[0].shape[1], settings)
        torch.manual_seed(2024)
        metrics = ours.pretrain(data)
        weights = {f"{name}.{k}": v.detach().numpy() for name, net in
                   [("encoder", ours.encoder), ("decoder", ours.decoder)] for k, v in net.state_dict().items()}
        diff = max(np.abs(weights[k] - his[f"{tag}/w/{k}"]).max() for k in weights)
        size = max(np.abs(his[f"{tag}/w/{k}"]).max() for k in weights)
        lr_last = ours.pretrain_optimizer.param_groups[0]["lr"]
        with torch.no_grad():
            x = torch.as_tensor(np.concatenate(data))
            mse = float(((ours.decoder(ours.encoder(x)) - x).double() ** 2).mean())
        print(f"{env}: pretrain {epochs:>3} epoch(s): max |weight ours − his| {diff:.2e} "
              f"(largest weight {size:.2f}); last-epoch lr ours {lr_last:.3e} his "
              f"{float(his[tag + '/lr_last']):.3e}; error on all data ours {mse:.6f} his "
              f"{float(his[tag + '/mse']):.6f}")


def our_part3(env, his):
    from icrl_bench.core.types import Step, Trajectory
    from icrl_bench.data.piles import load_pile
    from icrl_bench.methods.mce_icrl import MCEICRL, MCEICRLSettings
    from icrl_bench.registry import FEATURIZERS

    _, pile, featurizer = ENVS[env]
    featurize = FEATURIZERS[featurizer]
    expert, _ = load_pile(REPO / "expert_data" / pile)
    ends = np.cumsum(his["lengths"])
    nominal = [featurize(Trajectory([Step(o, a, None) for o, a in
                                     zip(his["nominal_obs"][e - n:e], his["nominal_acs"][e - n:e])]))
               for n, e in zip(his["lengths"], ends)]
    expert = [featurize(t) for t in expert]
    settings = MCEICRLSettings(**his_init_settings(env), batch_size=int(his["batch"]),
                               backward_iters=int(his["backward_iters"]),
                               theta_lr=float(his["theta_lr"]), encoder_lr=float(his["encoder_lr"]),
                               encoder_lr_decay=float(his["decay"]), truncate_to_shorter_pile=True)
    ours = MCEICRL(expert[0].shape[1], settings)
    n_nominal, n_expert = sum(map(len, nominal)), sum(map(len, expert))
    print(f"{env}: nominal {n_nominal} steps, expert {n_expert}: his batches use the first "
          f"{min(n_nominal, n_expert)} of each")
    np.random.seed(77)
    for round_ in range(2):
        metrics = ours.update(expert, nominal)
        weights = {f"encoder.{k}": v.detach().numpy() for k, v in ours.encoder.state_dict().items()}
        dw = max(np.abs(weights[k] - his[f"r{round_}/w/{k}"]).max() for k in weights)
        dl = np.abs(ours.lambdas.detach().numpy()
                    - np.log1p(np.exp(his[f"r{round_}/theta"]))).max()
        dm = max(abs(metrics[k] - float(his[f"r{round_}/m/{k}"]))
                 for k in ["backward/cn_loss", "backward/theta_min", "backward/theta_max"])
        print(f"{env}: round {round_}: encoder lr ours {metrics['backward/encoder_lr']:.3e} his "
              f"{float(his[f'r{round_}/lr']):.3e}; max |Δ encoder weight| {dw:.2e}, |Δλ| {dl:.2e}, "
              f"|Δ metrics| {dm:.2e} (loss {metrics['backward/cn_loss']:.4f}, "
              f"λ {metrics['backward/theta_min']:.4f}..{metrics['backward/theta_max']:.4f})")


def his_init_settings(env):
    """Our settings for his starting network (part 1's init file)."""
    d = json.load(open(HIS_REPO / "mce_icrl/config" / ENVS[env][0]))
    return dict(feature_dims=d.get("cn_feature_dims", 64), hidden_sizes=tuple(d["cn_layers"]),
                theta_init=float(d.get("cn_theta_initial_value", 1.0)), lambda_floor_bug=True,
                init_weights=str(REPO / "expert_data" / f"{env}_baert_cn_init.npz"))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--his-half":
        part, env, out, seed = sys.argv[2:6]
        {"1": his_part1, "2": his_part2, "3": his_part3}[part](env, out, seed)
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--envs", nargs="+", default=list(ENVS), choices=list(ENVS))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for env in args.envs:
            out = os.path.join(tmp, f"his_part{args.part}_{env}.npz")
            run_his(args.part, env, out, seed=0)
            if args.part == 1:
                out7 = os.path.join(tmp, f"his_part1_{env}_seed7.npz")
                run_his(1, env, out7, seed=7)
                our_part1(env, np.load(out), np.load(out7))
            elif args.part == 2:
                our_part2(env, np.load(out))
            else:
                our_part3(env, np.load(out))


if __name__ == "__main__":
    main()
