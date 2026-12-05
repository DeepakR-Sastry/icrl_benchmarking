import pytest
import yaml

from icrl_bench.agents.ppo_lagrangian import PPOLagrangianSettings
from icrl_bench.config import Named, load_config, parse_config, save_config
from icrl_bench.core.loop import GACLLoopSettings, ICRLLoopSettings
from icrl_bench.methods.maximum_entropy import MaximumEntropySettings

TEXT = """
nominal_env: {name: lap_grid_world}
eval_env: {name: lap_grid_world, constrained: true}
true_cost: {name: lap_grid_world}
featurizer: {name: lap_grid_world}
expert: expert_data/lgw_forward.pkl
n_envs: 5
agent: {name: ppo_lagrangian, target_kl: 0.01}
method: {name: maximum_entropy, hidden_sizes: [20], learning_rate: 0.003,
         backward_iters: 20, input_columns: [0, 0, 1]}
loop: {n_rounds: 12, steps_per_round: 10000}
seed: 3
"""


def raw(**changes):
    """The config above as a dict, with some top-level entries replaced."""
    return {**yaml.safe_load(TEXT), **changes}


def test_reads_the_settings_validate_icrl_lgw_uses(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(TEXT)
    config = load_config(path)
    assert config.eval_env.name == "lap_grid_world"
    assert config.eval_env.args == {"constrained": True}
    assert config.agent.args == PPOLagrangianSettings(target_kl=0.01, seed=3)
    # Lists become tuples, as the dataclass fields are typed.
    assert config.method.args == MaximumEntropySettings(
        hidden_sizes=(20,), learning_rate=0.003, backward_iters=20, input_columns=(0, 0, 1), seed=3)
    # No loop name: the ICRL loop (docs/decisions.md, 2026-11-01).
    assert config.loop == Named("icrl", ICRLLoopSettings(n_rounds=12, steps_per_round=10_000, seed=3))


@pytest.mark.parametrize("changes, message", [
    (dict(extra=1), "not used by this loop \\['extra'\\]"),
    (dict(method={"name": "maximum_entropi"}), "is not one of"),
    (dict(method={"name": "maximum_entropy", "hidden_size": [20]}), "unknown setting 'hidden_size'"),
    (dict(agent={"name": "ppo_lagrangian", "seed": 1}), "set the seed once"),
    (dict(loop={"steps_per_round": "1e4"}), "is text"),
    (dict(eval_env={"name": "lap_grid_world", "max_episode_steps": "1.0e4"}), "is text"),
    (dict(method={"name": "maximum_entropy", "importance_sampling": "false"}), "is text"),
    (dict(nominal_env={"name": "lap_grid_world", "constrained": "False"}), "is text"),
    (dict(featurizer={"name": "lap_grid_world", "scale": 2}), "take no arguments"),
    (dict(loop={"name": "gail"}), "is not one of"),
    (dict(loop={"name": "gacl", "n_rounds": 12}), "unknown setting 'n_rounds'"),
    (dict(method={"name": "gacl"}), "does not run in loop 'icrl'"),
    (dict(loop={"name": "gacl"}), "does not run in loop 'gacl'"),
])
def test_mistakes_are_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        parse_config(raw(**changes))


def test_a_true_cost_that_does_not_fit_an_env_is_refused(monkeypatch):
    from icrl_bench import registry
    monkeypatch.setitem(registry.TRUE_COSTS, "wall_behind", (None, {"some_mujoco_env"}))
    with pytest.raises(ValueError, match="does not apply"):
        parse_config(raw(true_cost={"name": "wall_behind"}))


def test_a_saved_config_reads_back_identical(tmp_path):
    config = parse_config(raw())
    save_config(config, tmp_path / "saved.yaml")
    assert load_config(tmp_path / "saved.yaml") == config
    # Defaults are written out, not just what the file set.
    saved = yaml.safe_load((tmp_path / "saved.yaml").read_text())
    assert saved["method"]["reg_coeff"] == MaximumEntropySettings().reg_coeff
    assert "seed" not in saved["agent"]


def test_a_seed_override_reaches_every_settings_block(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(TEXT)
    config = load_config(path, seed=7)
    assert config.seed == config.agent.args.seed == config.method.args.seed == config.loop.args.seed == 7


def test_a_named_loop_gets_its_own_settings_and_is_saved_by_name(tmp_path):
    config = parse_config(raw(agent={"name": "ppo"}, method={"name": "gacl"},
                              loop={"name": "gacl", "total_steps": 120000}))
    assert config.loop == Named("gacl", GACLLoopSettings(total_steps=120_000, seed=3))
    save_config(config, tmp_path / "saved.yaml")
    assert yaml.safe_load((tmp_path / "saved.yaml").read_text())["loop"]["name"] == "gacl"
    assert load_config(tmp_path / "saved.yaml") == config


def hc_icl(**changes):
    """An ICL HalfCheetah config as a dict (only what the checks need)."""
    return raw(**{"nominal_env": {"name": "half_cheetah_with_pos"},
                  "eval_env": {"name": "half_cheetah_with_pos"},
                  "true_cost": {"name": "half_cheetah_with_pos", "wall_x": -1},
                  "featurizer": {"name": "half_cheetah_with_pos_x"},
                  "method": {"name": "icl"}, "loop": {"name": "icl"},
                  "metrics_grid": {"name": "half_cheetah_with_pos"}, **changes})


def test_a_metrics_grid_is_read_saved_and_read_back(tmp_path):
    config = parse_config(hc_icl())
    assert config.metrics_grid == Named("half_cheetah_with_pos", {})
    save_config(config, tmp_path / "saved.yaml")
    assert yaml.safe_load((tmp_path / "saved.yaml").read_text())["metrics_grid"] == {
        "name": "half_cheetah_with_pos"}
    assert load_config(tmp_path / "saved.yaml") == config


def test_no_metrics_grid_stays_absent(tmp_path):
    config = parse_config(raw())
    assert config.metrics_grid is None
    save_config(config, tmp_path / "saved.yaml")
    assert "metrics_grid" not in yaml.safe_load((tmp_path / "saved.yaml").read_text())


@pytest.mark.parametrize("changes, message", [
    (dict(loop={"name": "icrl"}, method={"name": "maximum_entropy"}), "does not log ICL metrics"),
    (dict(metrics_grid={"name": "half_cheetah_with_pos", "x": 1}), "takes no arguments"),
    (dict(metrics_grid={"name": "nope"}), "is not one of"),
])
def test_metrics_grid_mistakes_are_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        parse_config(hc_icl(**changes))


def test_a_metrics_grid_on_the_wrong_env_is_refused():
    with pytest.raises(ValueError, match="does not apply"):
        parse_config(raw(method={"name": "icl"}, loop={"name": "icl"},
                         metrics_grid={"name": "half_cheetah_with_pos"}))


def test_a_loop_needs_only_the_blocks_its_arguments_are_built_from(tmp_path, monkeypatch):
    # A stand-in loop that takes only the expert pile: its config has no
    # env, cost, featurizer, agent or method block (MLCI design 6).
    from dataclasses import dataclass

    from icrl_bench import registry
    from icrl_bench.run import build

    @dataclass(frozen=True)
    class Settings:
        seed: int = 0

    def expert_only(expert, settings=None, callback=None):
        return []

    monkeypatch.setitem(registry.LOOPS, "expert_only", (expert_only, Settings, set()))
    small = {"expert": "expert_data/lgw_forward.pkl", "loop": {"name": "expert_only"}, "seed": 3}
    config = parse_config(small)
    assert config.agent is None and config.method is None and config.nominal_env is None
    save_config(config, tmp_path / "saved.yaml")
    assert set(yaml.safe_load((tmp_path / "saved.yaml").read_text())) == {"expert", "loop", "seed"}
    assert load_config(tmp_path / "saved.yaml") == config
    assert set(build(config)) == {"expert"}

    with pytest.raises(ValueError, match=r"not used by this loop \['agent'\]"):
        parse_config({**small, "agent": {"name": "ppo"}})
    with pytest.raises(ValueError, match=r"missing \['expert'\]"):
        parse_config({"loop": {"name": "expert_only"}, "seed": 3})


def test_every_existing_loop_still_needs_every_block():
    with pytest.raises(ValueError, match=r"missing \['featurizer'\]"):
        parse_config({k: v for k, v in raw().items() if k != "featurizer"})


def test_an_mlci_config_has_no_agent_method_or_env_copies():
    from icrl_bench.core.loop import MLCILoopSettings
    from icrl_bench.run import build

    mlci = {"nominal_env": {"name": "scobee_grid_world"},
            "expert": "expert_data/scobee_grid_world.pkl",
            "loop": {"name": "mlci", "d_kl_threshold": 0.1}, "seed": 0}
    config = parse_config(mlci)
    assert config.loop == Named("mlci", MLCILoopSettings(d_kl_threshold=0.1, seed=0))
    boxes = build(config)
    assert {"model", "expert"} <= set(boxes) and boxes["model"].transitions.shape == (81, 9, 81)
    with pytest.raises(ValueError, match="not used by this loop"):
        parse_config({**mlci, "method": {"name": "maximum_entropy"}})
    with pytest.raises(ValueError, match="0 tabular models"):
        parse_config({**mlci, "nominal_env": {"name": "lap_grid_world"}})


def test_true_constraints_block_is_read_saved_and_checked(tmp_path):
    mlci = {"nominal_env": {"name": "scobee_grid_world"},
            "expert": "expert_data/scobee_grid_world.pkl",
            "loop": {"name": "mlci"}, "true_constraints": {"name": "scobee_grid_world"},
            "seed": 0}
    config = parse_config(mlci)
    assert config.true_constraints == Named("scobee_grid_world", {})
    save_config(config, tmp_path / "saved.yaml")
    assert load_config(tmp_path / "saved.yaml") == config
    with pytest.raises(ValueError, match="takes no arguments"):
        parse_config({**mlci, "true_constraints": {"name": "scobee_grid_world", "x": 1}})
    with pytest.raises(ValueError, match="does not grade"):
        parse_config(raw(true_constraints={"name": "scobee_grid_world"}))
