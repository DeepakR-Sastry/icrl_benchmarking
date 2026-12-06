import numpy as np
import torch

from icrl_bench.methods.mce_icrl import MCEICRL, MCEICRLSettings, softplus_inverse


def test_cost_is_features_times_lambda():
    # 2 features, λ = softplus(θ) = [1, 1]; force φ = [0.3, 0.9]: cost 1.2.
    method = MCEICRL(3, MCEICRLSettings(feature_dims=2, hidden_sizes=(4,), theta_init=1.0))
    assert torch.allclose(method.lambdas, torch.ones(2, dtype=torch.float64))
    last = method.encoder[-2]                      # the Linear before the sigmoid
    with torch.no_grad():
        last.weight.zero_()
        last.bias.copy_(torch.logit(torch.tensor([0.3, 0.9])))
    assert np.allclose(method.cost(np.zeros((1, 3))), [1.2])
    features = method.encoder(torch.randn(50, 3))
    assert features.min() > 0 and features.max() < 1


def test_lambda_floor_bug_values():
    # His floor: softplus⁻¹ applied twice (λ ≥ 0.541 when λ starts at 1).
    on = MCEICRL(3, MCEICRLSettings(theta_init=1.0, lambda_floor_bug=True))
    assert np.isclose(on.theta_floor, -0.330893, atol=1e-6)
    assert np.isclose(torch.nn.functional.softplus(torch.tensor(on.theta_floor)).item(), 0.5413, atol=1e-4)
    small = MCEICRL(3, MCEICRLSettings(theta_init=0.1, lambda_floor_bug=True))
    assert np.isclose(small.theta_floor, np.log(1e-8))
    assert MCEICRL(3, MCEICRLSettings(lambda_floor_bug=False)).theta_floor is None
    assert np.isclose(softplus_inverse(1.0), np.log(np.e - 1))


def test_init_weights_load_over_the_built_networks(tmp_path):
    settings = MCEICRLSettings(hidden_sizes=(5,), feature_dims=4, seed=1)
    source = MCEICRL(3, settings)
    weights = {f"{name}.{k}": v.detach().numpy()
               for name, net in [("encoder", source.encoder), ("decoder", source.decoder)]
               for k, v in net.state_dict().items()}
    np.savez(tmp_path / "init.npz", **weights)
    other = MCEICRL(3, MCEICRLSettings(hidden_sizes=(5,), feature_dims=4, seed=2,
                                       init_weights=str(tmp_path / "init.npz")))
    x = np.random.default_rng(0).normal(size=(10, 3))
    assert np.array_equal(other.cost(x), source.cost(x))
    assert not np.array_equal(MCEICRL(3, MCEICRLSettings(hidden_sizes=(5,), feature_dims=4,
                                                         seed=2)).cost(x), source.cost(x))


def small_pretrainer(**kwargs):
    settings = dict(feature_dims=3, hidden_sizes=(8,), batch_size=4, pretrain_lr=0.01, seed=0)
    settings.update(kwargs)
    return MCEICRL(5, MCEICRLSettings(**settings))


def test_pretrain_lr_schedule_intended_and_quirk_g():
    data = [np.random.default_rng(0).normal(size=(10, 5)).astype(np.float32)]
    # Epoch e's lr = lr * decay**(horizon * e / epochs); last epoch e = 2.
    intended = small_pretrainer(pretrain_epochs=3, pretrain_lr_decay=0.5)
    intended.pretrain(data)
    assert np.isclose(intended.pretrain_optimizer.param_groups[0]["lr"], 0.01 * 0.5 ** 2)
    his = small_pretrainer(pretrain_epochs=3, pretrain_lr_decay=0.5, pretrain_decay_horizon=6)
    his.pretrain(data)                               # 0.5 ** (6 * 2 / 3)
    assert np.isclose(his.pretrain_optimizer.param_groups[0]["lr"], 0.01 * 0.5 ** 4)


def test_pretrain_lowers_the_error_and_draws_like_his_dataloader():
    rng = np.random.default_rng(1)
    data = [rng.normal(size=(7, 5)).astype(np.float32), rng.normal(size=(6, 5)).astype(np.float32)]
    method = small_pretrainer(pretrain_epochs=30)
    x = torch.as_tensor(np.concatenate(data))
    error = lambda: float(((method.decoder(method.encoder(x)) - x) ** 2).mean().detach())
    before = error()
    torch.manual_seed(9)
    metrics = method.pretrain(data)
    assert error() < before and metrics["pretrain/last_epoch_loss"] < metrics["pretrain/first_epoch_loss"]
    after_pretrain = torch.get_rng_state()
    torch.manual_seed(9)                             # per epoch: base seed, then randperm(13)
    for _ in range(30):
        torch.empty((), dtype=torch.int64).random_()
        torch.randperm(13)
    assert torch.equal(torch.get_rng_state(), after_pretrain)


def backward_method(**kwargs):
    settings = dict(feature_dims=3, hidden_sizes=(6,), batch_size=4, backward_iters=1,
                    theta_lr=0.01, encoder_lr=0.01, seed=0)
    settings.update(kwargs)
    return MCEICRL(4, MCEICRLSettings(**settings))


def piles(n_expert=10, n_nominal=17, seed=0):
    rng = np.random.default_rng(seed)
    return ([rng.normal(size=(n_expert, 4)).astype(np.float32)],
            [rng.normal(1.0, 1.0, size=(n_nominal, 4)).astype(np.float32)])


def test_full_batch_loss_is_minus_the_cost_gap():
    expert, nominal = piles()
    method = backward_method(batch_size=None)
    gap = method.cost(nominal[0]).mean() - method.cost(expert[0]).mean()
    metrics = method.update(expert, nominal)
    assert np.isclose(metrics["backward/cn_loss"], -gap)


def test_truncation_ignores_nominal_steps_past_the_expert_pile():
    expert, nominal = piles(n_expert=8, n_nominal=20)
    changed = [nominal[0].copy()]
    changed[0][8:] += 5.0                         # only steps 8.. differ
    lambdas = {}
    for truncate in (True, False):
        for name, data in [("same", nominal), ("changed", changed)]:
            method = backward_method(truncate_to_shorter_pile=truncate)
            np.random.seed(3)
            method.update(expert, data)
            lambdas[truncate, name] = method.lambdas.detach().numpy()
    assert np.array_equal(lambdas[True, "same"], lambdas[True, "changed"])
    assert not np.array_equal(lambdas[False, "same"], lambdas[False, "changed"])


def test_lambda_floor_bug_stops_lambda_at_0_541():
    # Expert steps costlier than nominal ones push λ down.
    nominal, expert = piles()
    method = backward_method(lambda_floor_bug=True, theta_lr=1.0, backward_iters=50)
    method.update(expert, nominal)
    assert method.lambdas.min().item() >= 0.5413 - 1e-4
    free = backward_method(theta_lr=1.0, backward_iters=50)
    free.update(expert, nominal)
    assert free.lambdas.min().item() < 0.5


def test_encoder_lr_decays_per_update():
    expert, nominal = piles()
    method = backward_method(encoder_lr=0.01, encoder_lr_decay=0.5)
    lrs = [method.update(expert, nominal)["backward/encoder_lr"] for _ in range(3)]
    assert np.allclose(lrs, [0.01, 0.005, 0.0025])


def test_intended_batches_use_every_step_once():
    method = backward_method(batch_size=4)
    np.random.seed(0)
    batches = list(method._batches(17, 10))        # ceil(10 / 4) = 3 batches
    assert len(batches) == 3
    assert sorted(np.concatenate([b[0] for b in batches])) == list(range(17))
    assert sorted(np.concatenate([b[1] for b in batches])) == list(range(10))
