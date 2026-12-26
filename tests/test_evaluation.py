import json
import sys

from PIL import Image

from pursuit.__main__ import main
from pursuit.training import train


def test_gauntlet(tmp_path, monkeypatch):
    path = tmp_path / "small.json"
    path.write_text(
        json.dumps(
            {
                "algorithm": "q",
                "opponent": "self",
                "world": {"limit": 4},
                "snapshot": 3,
                "stages": [{"steps": 6}],
            }
        )
    )
    out = tmp_path / "model"
    train(path, out)
    folder = tmp_path / "report"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pursuit",
            "eval",
            "--episodes",
            "2",
            "--checkpoint",
            str(out),
            "--out",
            str(folder),
            "--prior",
            str(out / "step-000000003"),
            "--curve",
        ],
    )
    main()
    report = json.loads((folder / "results.json").read_text())
    assert len(report["curve"]) == 2
    assert len(report["elo"]) == 8
    assert abs(sum(report["elo"].values()) - 8000) < 1e-6
    for file in ("replay.gif", "elo.png", "comparison.png"):
        with Image.open(folder / file) as image:
            image.verify()


def test_sampling_uses_repeatable_separate_stream():
    import numpy as np
    import pytest

    from pursuit.evaluation import move, sampling_rng

    class Policy:
        def __init__(self):
            self.cfg = {"algorithm": "ppo", "shape": [1, 1, 1]}

        def values(self, x):
            return np.array([[0.0, 0.0, 0.0, 0.0, 0.0]])

    player = Policy()
    obs = np.zeros((2, 1, 1, 1))

    def rollout():
        rng = sampling_rng(42, player, True)
        return [move(None, obs, 0, player, rng) for _ in range(50)]

    assert rollout() == rollout()
    assert len(set(rollout())) > 1
    assert move(None, obs, 0, player) == 0
    with pytest.raises(ValueError):
        sampling_rng(42, "random", True)
