"""Check the actual files shipped with the repository on a seeded board."""

from pathlib import Path

import numpy as np
import pytest

from pursuit.agents import load
from pursuit.env import ROLES, Pursuit
from pursuit.training import pad

MODELS = Path(__file__).resolve().parents[1] / "saved_models"


@pytest.mark.parametrize("model,role", [("q", "tom"), ("ppo", "tom"), ("ppo", "jerry")])
def test_pretrained_policy(model, role):
    if model == "ppo":
        pytest.importorskip("torch")
    agent = load(MODELS / model, role)
    env = Pursuit(agent.cfg["active_world"], opponent=None)
    obs, _ = env.reset(seed=100000)
    i = ROLES.index(role)
    batch = pad(obs[i : i + 1], agent.cfg["shape"])
    scores = agent.values(batch)
    assert scores.shape == (1, len(env.moves))
    assert np.isfinite(scores).all()
    if model == "q":
        assert agent.table
    elif role == "tom":
        exported = load(MODELS / model / "policy.pt", role)
        assert exported.cfg["active_world"] == agent.cfg["active_world"]
        np.testing.assert_allclose(exported.values(batch), scores, atol=1e-6)
    actions = [0, 0]
    actions[i] = int(scores.argmax())
    env.step(actions)
    env.close()
