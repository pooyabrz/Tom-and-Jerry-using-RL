import json

import numpy as np
import pytest

from pursuit.agents import load
from pursuit.env import Pursuit
from pursuit.training import train
from pursuit.viz import draw


@pytest.mark.parametrize("algorithm", ["q", "sarsa", "ppo", "dqn", "sac"])
def test_training(tmp_path, algorithm):
    deep = algorithm in ("ppo", "dqn", "sac")
    if deep:
        torch = pytest.importorskip("torch")
    cfg = {
        "algorithm": algorithm,
        "workers": 2,
        "async": algorithm == "sarsa",
        "tensorboard": algorithm == "ppo",
        "world": {"limit": 3},
        "batch": 2,
        "horizon": 3,
        "sync": 2,
        "snapshot": 4,
        "stages": [
            {"steps": 8},
            {"opponent": "self", "steps": 8},
            {"opponent": "pfsp", "steps": 12, "world": {"radius": 2, "stack": 2}},
        ],
    }
    path = tmp_path / "test.json"
    path.write_text(json.dumps(cfg))
    out = tmp_path / "out"
    train(path, out)
    assert (out / "metrics.jsonl").read_text()
    e = Pursuit({"radius": 2, "stack": 2}, opponent=None)
    e.reset(seed=1)
    agent = load(out, "tom")
    assert agent.cfg["steps"] == 28
    assert draw(e, "hatp", agent).width > 0
    if deep:
        x = np.ones((1, *agent.cfg["shape"]), dtype=np.uint8)
        agent.export(out / "agent.pt")
        (out / "agent.json").write_text(json.dumps(agent.cfg))
        exported = load(out / "agent.pt", "tom")
        assert draw(e, "ha", exported).tobytes() == draw(e, "ha", agent).tobytes()
        if algorithm == "ppo":
            assert list(out.glob("events.out.tfevents.*"))
        net = exported.policy
        np.testing.assert_allclose(
            net(torch.tensor(x)).detach().numpy(), agent.values(x)
        )
    else:
        second = tmp_path / "repeat"
        train(path, second)
        for role in ("tom", "jerry"):
            assert (out / role).read_bytes() == (second / role).read_bytes()


def test_curriculum_threshold(tmp_path):
    path = tmp_path / "fast.json"
    path.write_text(
        json.dumps(
            {
                "algorithm": "q",
                "world": {"limit": 1},
                "stages": [{"steps": 50, "window": 3, "win_rate": 0}, {"steps": 5}],
            }
        )
    )
    train(path, tmp_path / "fast")
    cfg = load(tmp_path / "fast", "tom").cfg
    assert cfg["steps"] == 8 and cfg["stage"] == 1


def test_pfsp_favors_difficult_snapshots():
    import random

    from pursuit.training import Pool

    pool = Pool(2)
    pool.entries = [
        ("easy", np.array([9, 1]), np.array([10, 10])),
        ("hard", np.array([1, 9]), np.array([10, 10])),
    ]
    random.seed(1)
    assert sum(pool.sample(0)[0] == "hard" for _ in range(100)) > 90
    assert sum(pool.sample(1)[0] == "easy" for _ in range(100)) > 90
