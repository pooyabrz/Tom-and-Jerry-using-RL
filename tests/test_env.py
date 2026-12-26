import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from pursuit.baselines import BOTS, act, route
from pursuit.env import Pursuit, connected


@pytest.mark.parametrize("opponent", [None, "random"])
@pytest.mark.parametrize("radius", [None, 1])
def test_contract(opponent, radius):
    e = Pursuit(
        {"radius": radius, "stack": 2}, opponent=opponent, render_mode="rgb_array"
    )
    check_env(e, skip_render_check=True)
    assert e.render().shape == (532, 472, 3)
    e.close()


def test_memory():
    env = Pursuit({"radius": 1, "stack": 2, "density": 0}, opponent=None)
    x, _ = env.reset(seed=21)
    assert x.shape == (2, 20, 3, 3)
    y, *_ = env.step([1, 2])
    np.testing.assert_array_equal(x[:, 10:], y[:, :10])
    np.testing.assert_array_equal(x[:, :10], x[:, 10:])


@pytest.mark.parametrize("seed", range(30))
def test_layout(seed):
    e = Pursuit({"width": 8, "height": 5, "density": 0.55})
    e.reset(seed=seed)
    assert len(e.walls) == 22
    assert connected(e.cells - e.walls - {e.hole[0]})
    assert len(route(e, 1, "astar")) == len(route(e, 1, "bfs")) > 0


@pytest.mark.parametrize("bot", BOTS)
def test_replay(bot):
    e = Pursuit({"limit": 10}, role="jerry", opponent=bot)

    def run():
        obs, _ = e.reset(seed=9)
        trace = []
        while not e.reason:
            obs, r, *_ = e.step(act(e, 1, "threat"))
            trace.append((obs.tobytes(), r, e.reason))
        return trace

    assert run() == run()


def custom(**cfg):
    e = Pursuit(dict(density=0, hole=False, traps=0, doors=0, **cfg), opponent=None)
    e.reset(seed=2)
    e.pos = ((0, 0), (0, 1))
    e.paths = [[p] for p in e.pos]
    e.cheese = {(0, 2)}
    return e


def test_swap_and_priority():
    e = custom(limit=1)
    _, r, end, trunc, info = e.step([3, 2])
    assert end and not trunc and info["reason"] == "capture" and r == 10
    assert info["rewards"].tolist() == [10, -10]
    e = custom(limit=1)
    assert e.step([4, 3])[-1]["reason"] == "completion"
    e = custom(limit=1)
    assert e.step([4, 4])[2:4] == (False, True)


def test_trap_door_hole():
    e = custom()
    e.traps = {(1, 0)}
    e.doors = {(1, 1)}
    info = e.step([1, 1])[-1]
    assert info["traps"].tolist() == [1, 0]
    assert not e.traps and not e.doors
    e.step([1, 1])
    assert e.pos == ((1, 0), (1, 1))
    e.hole = ((2, 1), (0, 2))
    assert e.step([1, 1])[-1]["reason"] == "completion"


def test_asymmetric_shaping():
    env = custom()
    env.rewards = {"tom": {"distance": 1, "backtrack": -2}, "jerry": {"idle": -0.25}}
    first = env.step([1, 4])[-1]["rewards"]
    second = env.step([0, 4])[-1]["rewards"]
    np.testing.assert_allclose(first + second, [-2, -0.5])


def test_hidden_opponent_status():
    e = custom(radius=1)
    e.pos = ((0, 0), (4, 4))
    e.frozen = [True, True]
    obs = e.observe()
    assert obs[0, 8].any() and not obs[0, 9].any()
    assert obs[1, 9].any() and not obs[1, 8].any()
