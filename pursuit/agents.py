import json
from pathlib import Path

import numpy as np


class Tabular:
    def __init__(self, cfg):
        self.cfg = cfg
        self.table = {}
        self.n = cfg["actions"]

    def values(self, x):
        return np.array([self.table.get(s.tobytes(), np.zeros(self.n)) for s in x])

    def choose(self, x, epsilon):
        return explore(self.values(x), epsilon)

    def update(self, x, a, r, y, done, next_actions):
        q = self.values(y)
        target = (
            q.max(1)
            if self.cfg["algorithm"] == "q"
            else q[np.arange(len(y)), next_actions]
        )
        for s, k, v in zip(x, a, r + self.cfg["gamma"] * (~done) * target):
            row = self.table.setdefault(s.tobytes(), np.zeros(self.n))
            row[k] += self.cfg["lr"] * (v - row[k])

    def save(self, path):
        data = {k.hex(): v.tolist() for k, v in self.table.items()}
        Path(path).write_text(json.dumps(data))


def explore(values, epsilon):
    greedy = values.argmax(1)
    return np.where(
        np.random.random(len(values)) < epsilon,
        np.random.randint(values.shape[1], size=len(values)),
        greedy,
    )


def create(cfg):
    if cfg["algorithm"] in ("q", "sarsa"):
        return Tabular(cfg)
    from .deep import Deep

    return Deep(cfg)


def load(folder, role):
    folder = Path(folder)
    if folder.suffix == ".pt":
        from .deep import Exported

        return Exported(folder, role)
    cfg = json.loads((folder / "config.json").read_text())
    cfg["device"] = "cpu"
    agent = create(cfg)
    path = folder / role
    if isinstance(agent, Tabular):
        agent.table = {
            bytes.fromhex(k): np.array(v)
            for k, v in json.loads(path.read_text()).items()
        }
    else:
        agent.restore(path)
    return agent
