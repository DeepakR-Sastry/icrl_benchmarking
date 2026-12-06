"""From a checked Config to a finished run: build every box, then run the
loop the config names (docs/design.md, "One entry point")."""

import csv
import inspect
from functools import partial
from pathlib import Path

from icrl_bench.config import save_config
from icrl_bench.core.vector_env import make_vector_env
from icrl_bench.data.piles import load_pile
from icrl_bench.registry import (AGENTS, ENVS, FEATURIZERS, FORBIDDEN_STATES, LOOPS, METHODS,
                                 METRIC_GRIDS, TRUE_CONSTRAINTS, TRUE_COSTS,
                                 tabular_model_for)


def build(config):
    """Config -> every box the config's loop takes, by its argument name.
    A box is built only if the config has its blocks (config.py requires
    exactly the blocks the loop uses; docs/decisions.md 2026-12-05, MLCI
    design 6). The agent comes as `agent` or as the factory `make_agent`,
    whichever the loop takes.

    Builds in the order scripts/validate_icrl_lgw.py does (expert, envs,
    agent, method): each constructor reseeds torch, so the order changes
    the numbers. The expert path is relative to the working directory."""
    loop_fn, _, _ = LOOPS[config.loop.name]
    takes = inspect.signature(loop_fn).parameters
    boxes = {}

    if config.nominal_env is not None:
        def make_nominal_env():
            return ENVS[config.nominal_env.name](**config.nominal_env.args)
        boxes["make_nominal_env"] = make_nominal_env
        if "model" in takes:  # MLCI: the env's known model as tables
            boxes["model"] = tabular_model_for(config.nominal_env.name)()
    if config.eval_env is not None:
        def make_eval_env():
            return ENVS[config.eval_env.name](**config.eval_env.args)
        boxes["make_eval_env"] = make_eval_env
    if config.true_cost is not None:
        # A rule's config arguments are fixed ahead of time, as Malik's
        # partial(wall_behind, -3).
        true_cost_fn, _ = TRUE_COSTS[config.true_cost.name]
        boxes["true_cost"] = partial(true_cost_fn, **config.true_cost.args)
    if config.featurizer is not None:
        boxes["featurize"] = FEATURIZERS[config.featurizer.name]

    if config.expert is not None:
        boxes["expert"], _ = load_pile(config.expert)
    if config.n_envs is not None:
        # No cost yet: each loop sets its copies' cost before the first step.
        # The true cost also goes to each copy's TrainingEpisodeMonitor (logging
        # only; docs/decisions.md 2026-11-27).
        boxes["envs"] = make_vector_env(boxes["make_nominal_env"], config.n_envs, None,
                                        monitor_cost=boxes["true_cost"])
    if config.agent is not None:
        agent_cls, _ = AGENTS[config.agent.name]
        envs = boxes["envs"]

        def make_agent():
            return agent_cls(envs.single_observation_space, envs.single_action_space,
                             config.agent.args)

        # A loop takes either one agent (run_icrl, run_gacl), built here at its
        # place in the order, or the factory (run_icl: a fresh agent each round),
        # and then no agent is built: an unused one would still reseed
        # (docs/decisions.md 2026-11-08).
        if "agent" in takes:
            boxes["agent"] = make_agent()
        else:
            boxes["make_agent"] = make_agent
    if config.method is not None:
        method_cls, _ = METHODS[config.method.name]
        n_features = boxes["featurize"](boxes["expert"][0]).shape[1]
        boxes["method"] = method_cls(n_features, config.method.args)
    # ICL's metric grid, only if the config names one (config.py allows it
    # only for loops that take metric_grid). Builds no network, so it
    # doesn't touch the random streams.
    if config.metrics_grid is not None:
        boxes["metric_grid"] = METRIC_GRIDS[config.metrics_grid.name][0]()
    # MLCI's true list, grading only (config.py allows it only for loops
    # that take true_constraints).
    if config.true_constraints is not None:
        boxes["true_constraints"] = TRUE_CONSTRAINTS[config.true_constraints.name][0]()
    # Real state violations, grading only (config.py allows it only for loops
    # that take forbidden_state); arguments as true_cost's.
    if config.forbidden_state is not None:
        rule, _ = FORBIDDEN_STATES[config.forbidden_state.name]
        boxes["forbidden_state"] = partial(rule, **config.forbidden_state.args)
    return boxes


def run(config, run_dir, callback=None):
    """Build every box, run the loop the config names (LOOPS), and write the
    run folder: config.yaml (every setting, defaults filled in) and
    metrics.csv (one row per round, or per rollout for GACL, written as
    soon as it ends, so a crash keeps every finished row). Refuses a folder that already holds a run, so results
    are never overwritten. callback, if given, is called with each row
    after it is written (e.g. to log to wandb). Returns the loop's log."""
    run_dir = Path(run_dir)
    if (run_dir / "config.yaml").exists():
        raise FileExistsError(f"{run_dir} already holds a run")
    run_dir.mkdir(parents=True, exist_ok=True)
    # Written first, so even a crashed run records what it was.
    save_config(config, run_dir / "config.yaml")

    with open(run_dir / "metrics.csv", "w", newline="") as f:
        writer = None

        def write_row(row):
            nonlocal writer
            if writer is None:  # columns = the first row's keys
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if callback is not None:
                callback(row)

        loop_fn, _, _ = LOOPS[config.loop.name]
        accepted = inspect.signature(loop_fn).parameters
        boxes = {k: v for k, v in build(config).items() if k in accepted}
        return loop_fn(**boxes, settings=config.loop.args, callback=write_row)
