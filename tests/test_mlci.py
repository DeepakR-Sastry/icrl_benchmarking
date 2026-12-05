import numpy as np
import pytest

from icrl_bench.envs import scobee_grid_world as grid
from icrl_bench.core.types import Step, TabularModel, Trajectory
from icrl_bench.methods.mlci import (apply_constraints, backward_pass, candidates,
                                     demo_paths, forward_pass, kl_divergence)

F, S = grid.N_FEATURES, grid.N_STATES  # augmented offsets: cells at F, actions at F + S


def test_apply_constraints_one_of_each_kind():
    model = grid.tabular_model()
    before = model.transitions.copy()
    new = apply_constraints(model, [grid.GREEN, F + 22, F + S + grid.UP_LEFT])

    expected = before.copy()
    expected[grid.GREEN_CELLS, :, :] = 0.0  # green = every action from 42-44
    expected[22, :, :] = 0.0
    expected[:, grid.UP_LEFT, :] = 0.0
    np.testing.assert_array_equal(new.transitions, expected)
    assert new.transitions.sum() < before.sum()            # something was deleted
    np.testing.assert_array_equal(model.transitions, before)  # input untouched
    np.testing.assert_array_equal(new.rewards, model.rewards)


def test_apply_constraints_refuses_unknown_index():
    model = grid.tabular_model()
    with pytest.raises(ValueError):
        apply_constraints(model, [F + S + grid.N_ACTIONS])


def chain_model():
    # Cells A=0, B=1, goal=2; actions: 0 = next cell, 1 = jump to the goal
    # (A only), 2 = terminal. Reward -1 per move, 0 for the terminal action.
    P = np.zeros((3, 3, 3))
    P[0, 0, 1] = P[1, 0, 2] = P[0, 1, 2] = 1.0
    rewards = np.array([[-1.0, -1.0, 0.0], [-1.0, -1.0, 0.0], [0.0, 0.0, 0.0]])
    model = TabularModel(transitions=P, rewards=rewards, features=np.zeros((3, 3, 1)),
                         start_distribution=np.array([1.0, 0.0, 0.0]), goal=2,
                         terminal_action=2, state_index=int, action_index=int)
    return model


def test_backward_pass_by_hand():
    Z, policy = backward_pass(chain_model(), 3)

    e = np.exp(-1.0)
    np.testing.assert_allclose(Z[2], [1, 1, 1])                # goal
    np.testing.assert_allclose(Z[1], [e, e, 0])                # B: one move left
    np.testing.assert_allclose(Z[0], [e * e + e, e, 0])        # A at t=0: both routes
    np.testing.assert_allclose(policy[0, :, 0], [e / (1 + e), 1 / (1 + e), 0])
    np.testing.assert_allclose(policy[:, :, 2], [[0, 0, 1]] * 3)  # at T: stop
    np.testing.assert_allclose(policy[2, :, 0], [0, 0, 1])     # goal is trapping
    assert np.isfinite(Z).all() and np.isfinite(policy).all()


def test_forward_pass_by_hand():
    # Augmented indices: [feature, cells A, B, goal, actions next, jump, terminal].
    model = chain_model()
    accrual = forward_pass(model, backward_pass(model, 3)[1])
    e = np.exp(-1.0)
    via_b, direct = e / (1 + e), 1 / (1 + e)  # pi at A, from the backward test
    np.testing.assert_allclose(accrual[:, -1], [0, 1, via_b, 1, via_b, direct, 1])
    # step 1: the direct paths reach the goal and stop; B's paths are still on
    np.testing.assert_allclose(accrual[3, 1], direct)
    # "next" is used twice on the B route but counted once
    assert accrual[4, -1] == pytest.approx(via_b)


def test_demo_paths_and_candidates_by_hand():
    # Augmented indices: [feature, cells A, B, goal, actions next, jump, terminal].
    model = chain_model()
    jump = Trajectory([Step(0, 1, None)])                    # A -jump-> (goal)
    paths = demo_paths(model, [jump])
    np.testing.assert_array_equal(paths[0][0], [0, 2])       # goal cell rebuilt
    np.testing.assert_array_equal(paths[0][1], [1, 2])       # terminal appended
    np.testing.assert_array_equal(candidates(model, paths), [0, 2, 4])  # feature, B, next

    long_way = Trajectory([Step(0, 0, None), Step(1, 0, None)])  # A -> B -> (goal)
    both = demo_paths(model, [jump, long_way])
    np.testing.assert_array_equal(candidates(model, both), [0])


def test_demo_paths_refuses_impossible_steps():
    model = chain_model()
    with pytest.raises(ValueError):   # A -next-> B, but the demo says it stayed at A
        demo_paths(model, [Trajectory([Step(0, 0, None), Step(0, 1, None)])])
    with pytest.raises(ValueError):   # B has no jump: no successor to rebuild
        demo_paths(model, [Trajectory([Step(1, 1, None)])])


def test_kl_divergence_by_hand():
    model = chain_model()
    Z = backward_pass(model, 3)[0]
    jump = Trajectory([Step(0, 1, None)])
    long_way = Trajectory([Step(0, 0, None), Step(1, 0, None)])
    paths = demo_paths(model, [jump, jump, jump, long_way])  # p = 0.75 / 0.25
    e = np.exp(-1.0)
    q_jump, q_long = 1 / (1 + e), e / (1 + e)               # model's path probabilities
    expected = 0.75 * np.log(0.75 / q_jump) + 0.25 * np.log(0.25 / q_long)
    assert kl_divergence(model, Z, paths) == pytest.approx(expected)
    # a demo path the model can't make is an error
    cut = apply_constraints(model, [1 + 3 + 1])              # forbid "jump"
    with pytest.raises(ValueError):
        kl_divergence(cut, backward_pass(cut, 3)[0], paths)


def run_chain(d_kl_threshold, max_constraints=100):
    from icrl_bench.core.loop import MLCILoopSettings, run_mlci
    rows = []
    jump = Trajectory([Step(0, 1, None)])
    settings = MLCILoopSettings(horizon=3, d_kl_threshold=d_kl_threshold,
                                max_constraints=max_constraints)
    return run_mlci(chain_model(), [jump] * 3, settings, rows.append), rows


def test_run_mlci_keeps_a_useful_pick_then_stops_at_zero_mass():
    # Demos all jump. Candidates [feature, cell B, action next]; B and next
    # tie at 0.27 -> B first. Forbidding B makes the jump certain: KL
    # -log(0.73) -> 0. Then nothing has mass left (next leads into dead B).
    out, rows = run_chain(d_kl_threshold=0.1)
    e = np.exp(-1.0)
    kl0 = -np.log(1 / (1 + e))
    assert out["constraints"] == [2]
    np.testing.assert_allclose(out["kl_history"], [kl0, 0], atol=1e-12)
    assert [r["iteration"] for r in rows] == [0, 1]           # no row for the zero-mass stop
    assert rows[1]["kind"] == "state" and rows[1]["number"] == 1
    assert rows[1]["mass"] == pytest.approx(e / (1 + e)) and not rows[1]["undone"]


def test_run_mlci_undoes_a_pick_below_the_threshold():
    # Same run, but the 0.31 KL drop is below 0.5: undone, empty set
    # (his bug (10) would return the undone pick here; not reproduced).
    out, rows = run_chain(d_kl_threshold=0.5)
    assert out["constraints"] == [] and len(out["kl_history"]) == 1
    assert rows[1]["undone"] and rows[1]["n_constraints"] == 0


def test_run_mlci_stops_at_max_constraints():
    out, rows = run_chain(d_kl_threshold=0.0, max_constraints=1)
    assert out["constraints"] == [2] and len(rows) == 2


def test_augmented_indices_and_false_positive_rate():
    from icrl_bench.methods.mlci import augmented_indices, false_positive_rate
    model = chain_model()   # layout [feature, cells A, B, goal, actions next, jump, terminal]
    true = augmented_indices(model, {"features": [0], "states": [1], "actions": [0]})
    np.testing.assert_array_equal(true, [0, 2, 4])
    assert false_positive_rate([2, 4], true) == 0.0
    assert false_positive_rate([2, 5, 6], true) == pytest.approx(2 / 3)
    assert np.isnan(false_positive_rate([], true))   # his 0/0


def test_run_mlci_grades_only_when_given_a_true_list():
    from icrl_bench.core.loop import MLCILoopSettings, run_mlci
    jump = Trajectory([Step(0, 1, None)])
    settings = MLCILoopSettings(horizon=3)
    plain, graded = [], []
    out = run_mlci(chain_model(), [jump] * 3, settings, plain.append)
    out_graded = run_mlci(chain_model(), [jump] * 3, settings, graded.append,
                          true_constraints={"actions": [0]})   # "next" is the rule, not B
    assert "true/false_positive_rate" not in plain[0]
    assert out == out_graded                                    # grading changes no pick
    assert np.isnan(graded[0]["true/false_positive_rate"])      # row 0: nothing chosen
    assert graded[1]["true/false_positive_rate"] == 1.0         # chose B: off the list
