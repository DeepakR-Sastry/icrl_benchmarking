"""Reads an experiment's YAML config into a checked Config (docs/design.md,
"Conventions"). Only reads and checks; building the boxes is the run
script's job."""

from dataclasses import asdict, dataclass, fields, is_dataclass

import inspect

import yaml

from icrl_bench.registry import (AGENTS, ENVS, FEATURIZERS, FORBIDDEN_STATES, LOOPS, METHODS,
                                 METRIC_GRIDS, TRUE_CONSTRAINTS, TRUE_COSTS,
                                 check_forbidden_state_fits, check_method_fits_loop,
                                 check_metric_grid_fits,
                                 check_true_constraints_fit, check_true_cost_fits,
                                 tabular_model_for)

ALWAYS_KEYS = {"loop", "seed"}
# Block -> the loop arguments built from it. A block is required iff the
# config's loop takes one of them, refused otherwise (docs/decisions.md
# 2026-12-05, MLCI design 6). Every loop before MLCI takes them all.
BLOCK_FEEDS = {
    "nominal_env": {"envs", "make_nominal_env", "model"},  # model: TABULAR_MODELS (MLCI)
    "eval_env": {"make_eval_env"},
    "true_cost": {"true_cost", "envs"},       # envs: the training-episode monitor
    "featurizer": {"featurize", "method"},    # method: n_features
    "expert": {"expert", "method"},           # method: n_features from expert[0]
    "n_envs": {"envs"},
    "agent": {"agent", "make_agent"},
    "method": {"method"},
}
# metrics_grid: ICL's CMSE / NAD grid (docs/decisions.md 2026-11-08);
# true_constraints: MLCI's grading list (2026-12-05, MLCI design 4);
# forbidden_state: is a sampled state a real violation (2026-12-06, MCE-ICRL).
OPTIONAL_KEYS = {"metrics_grid", "true_constraints", "forbidden_state"}


@dataclass(frozen=True)
class Named:
    """A box chosen by registry name. args: keyword arguments (envs, true
    costs, featurizers) or a settings dataclass (agents, methods, loop)."""
    name: str
    args: object


@dataclass(frozen=True)
class Config:
    """Built only by parse_config. A block the loop doesn't use is None."""
    nominal_env: Named | None = None
    eval_env: Named | None = None
    true_cost: Named | None = None
    featurizer: Named | None = None
    expert: str | None = None  # path of the expert pile file
    n_envs: int | None = None
    agent: Named | None = None
    method: Named | None = None
    loop: Named | None = None  # name defaults to "icrl" (docs/decisions.md, 2026-11-01)
    seed: int | None = None
    metrics_grid: Named | None = None  # only loops taking metric_grid (run_icl)
    true_constraints: Named | None = None  # only loops taking true_constraints (run_mlci)
    forbidden_state: Named | None = None  # only loops taking forbidden_state (run_mce_icrl)


def load_config(path, seed=None):
    """seed, if given, replaces the file's seed before checking, so one
    file serves every seed of an experiment."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    if seed is not None:
        raw["seed"] = seed
    return parse_config(raw)


def parse_config(raw):
    """raw: the dict read from YAML. Raises ValueError on any mistake."""
    missing = ALWAYS_KEYS - set(raw)
    if missing:
        raise ValueError(f"config keys: missing {sorted(missing)}")
    seed = raw["seed"]
    loop = _named({"name": "icrl", **raw["loop"]}, LOOPS, "loop", seed)
    takes = set(inspect.signature(LOOPS[loop.name][0]).parameters)
    needed = {block for block, feeds in BLOCK_FEEDS.items() if feeds & takes}
    known = ALWAYS_KEYS | needed | OPTIONAL_KEYS
    missing, unknown = needed - set(raw), set(raw) - known
    if missing or unknown:
        raise ValueError(f"config keys for loop {loop.name!r}: missing {sorted(missing)}, "
                         f"unknown or not used by this loop {sorted(unknown)}")

    def block(key, registry, settings=False):
        if key not in raw:
            return None
        return _named(raw[key], registry, key, seed if settings else None)

    config = Config(
        nominal_env=block("nominal_env", ENVS),
        eval_env=block("eval_env", ENVS),
        true_cost=block("true_cost", TRUE_COSTS),
        featurizer=block("featurizer", FEATURIZERS),
        expert=raw.get("expert"),
        n_envs=raw.get("n_envs"),
        agent=block("agent", AGENTS, settings=True),
        method=block("method", METHODS, settings=True),
        loop=loop,
        seed=seed,
        metrics_grid=block("metrics_grid", METRIC_GRIDS),
        true_constraints=block("true_constraints", TRUE_CONSTRAINTS),
        forbidden_state=block("forbidden_state", FORBIDDEN_STATES),
    )
    envs = [env for env in (config.nominal_env, config.eval_env) if env is not None]
    if config.featurizer is not None and config.featurizer.args:
        raise ValueError("featurizer: plain-function featurizers take no arguments")
    if config.true_cost is not None:
        for env in envs:
            check_true_cost_fits(config.true_cost.name, env.name)
    if config.method is not None:
        check_method_fits_loop(config.loop.name, config.method.name)
    if "model" in takes:
        tabular_model_for(config.nominal_env.name)  # refuse an env with no known model
    if config.metrics_grid is not None:
        if config.metrics_grid.args:
            raise ValueError("metrics_grid: a grid takes no arguments")
        if "metric_grid" not in takes:
            raise ValueError(f"metrics_grid: loop {config.loop.name!r} does not log ICL metrics")
        for env in envs:
            check_metric_grid_fits(config.metrics_grid.name, env.name)
    if config.true_constraints is not None:
        if config.true_constraints.args:
            raise ValueError("true_constraints: a list takes no arguments")
        if "true_constraints" not in takes:
            raise ValueError(f"true_constraints: loop {config.loop.name!r} does not grade "
                             f"against a constraint list")
        for env in envs:
            check_true_constraints_fit(config.true_constraints.name, env.name)
    if config.forbidden_state is not None:  # arguments allowed, as true_cost's
        if "forbidden_state" not in takes:
            raise ValueError(f"forbidden_state: loop {config.loop.name!r} does not count "
                             f"state violations")
        for env in envs:
            check_forbidden_state_fits(config.forbidden_state.name, env.name)
    return config


def save_config(config, path):
    """Write the config with every setting filled in (defaults too), in the
    format load_config reads, so the file alone reproduces the run."""
    def block(settings):
        values = asdict(settings) if is_dataclass(settings) else dict(settings)
        values.pop("seed", None)  # written once, at the top
        return {k: list(v) if isinstance(v, tuple) else v for k, v in values.items()}

    # Config's order; blocks the loop doesn't use (None) are absent, not null.
    raw = {f.name: getattr(config, f.name) for f in fields(config)
           if getattr(config, f.name) is not None}
    for key in ("nominal_env", "eval_env", "true_cost", "featurizer", "agent", "method", "loop",
                "forbidden_state"):
        if key in raw:
            raw[key] = {"name": raw[key].name, **block(raw[key].args)}
    for key in ("metrics_grid", "true_constraints"):  # name only, no arguments
        if key in raw:
            raw[key] = {"name": raw[key].name}
    with open(path, "w") as f:
        yaml.safe_dump(raw, f, sort_keys=False)


def _named(block, registry, where, seed=None):
    """{name: ..., rest} -> Named. With a seed, the registry entry's second
    item is a settings dataclass and the rest becomes that dataclass."""
    block = dict(block)
    name = block.pop("name", None)
    if name not in registry:
        raise ValueError(f"{where}: name {name!r} is not one of {sorted(registry)}")
    if seed is None:
        _check_no_numbers_or_booleans_as_text(block, where)
        return Named(name, block)
    settings_cls = registry[name][1]
    return Named(name, _settings(settings_cls, block, seed, where))


def _settings(settings_cls, block, seed, where):
    """Fill a settings dataclass from a config block; the config's one seed
    is added here."""
    _check_no_numbers_or_booleans_as_text(block, where)
    known = {f.name for f in fields(settings_cls)}
    for key in block:
        if key not in known:
            raise ValueError(f"{where}: unknown setting {key!r}")
        if key == "seed":
            raise ValueError(f"{where}: set the seed once, at the top of the config")
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in block.items()}
    return settings_cls(**values, seed=seed)


# YAML reads these unquoted as booleans; quoted, they are text, and any
# non-empty text counts as True in Python ("false" would mean on).
BOOLEAN_WORDS = {"true", "false", "yes", "no", "on", "off"}


def _check_no_numbers_or_booleans_as_text(block, where):
    """PyYAML reads 1e4 and 1.0e4 as text, not numbers (it needs 1.0e+4),
    and "false" in quotes as text, not a boolean; refuse any text that is
    really a number or a boolean."""
    for key, value in block.items():
        if isinstance(value, str):
            if value.lower() in BOOLEAN_WORDS:
                raise ValueError(f"{where}: {key} = {value!r} is text; write booleans unquoted: true or false")
            try:
                float(value)
            except ValueError:
                continue
            raise ValueError(f"{where}: {key} = {value!r} is text; write numbers like 1.0e+4 or 10000")
