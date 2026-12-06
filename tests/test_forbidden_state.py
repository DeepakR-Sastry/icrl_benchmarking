import numpy as np
import pytest

from icrl_bench.config import parse_config
from icrl_bench.envs import ant_wall, baert_grid_world, half_cheetah_with_pos
from icrl_bench.registry import check_forbidden_state_fits
from tests.test_config import raw


def test_rules():
    assert baert_grid_world.forbidden_state(baert_grid_world.one_hot(4))      # (4, 0)
    assert baert_grid_world.forbidden_state(baert_grid_world.one_hot(49))     # (4, 5)
    assert not baert_grid_world.forbidden_state(baert_grid_world.one_hot(58))  # (4, 6)
    for module, size in [(half_cheetah_with_pos, 18), (ant_wall, 113)]:
        obs = np.zeros(size)
        obs[0] = -3.0
        assert not module.forbidden_state(obs)       # his rule is strict: x < -3
        obs[0] = -3.01
        assert module.forbidden_state(obs)
        assert not module.forbidden_state(obs, wall_x=-5)


def test_rule_on_the_wrong_env_is_refused():
    check_forbidden_state_fits("ant_wall", "ant_wall")
    with pytest.raises(ValueError, match="does not apply"):
        check_forbidden_state_fits("baert_grid_world", "lap_grid_world")


def test_a_loop_that_does_not_count_state_violations_refuses_the_block():
    with pytest.raises(ValueError, match="does not count state violations"):
        parse_config(raw(forbidden_state={"name": "baert_grid_world"}))
