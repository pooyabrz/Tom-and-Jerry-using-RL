"""Export browser inference data and fixed Python-generated maps for GitHub Pages."""

import json
from pathlib import Path

import numpy as np
import torch

from .agents import load
from .env import Pursuit, World

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs" / "models"


def layouts(cfg):
    env = Pursuit(cfg["active_world"], opponent=None)
    boards = []
    for seed in range(100000, 100100):
        env.reset(seed=seed)
        board = env.board()
        boards.append([np.flatnonzero(channel).tolist() for channel in board[:8]])
    return boards


def export():
    DEST.mkdir(exist_ok=True, parents=True)
    for name in ("tom", "jerry"):
        agent = load(ROOT / "saved_models/ppo", name)
        if agent.cfg["shape"] != [30, 7, 7] or World(
            **agent.cfg["active_world"]
        ) != World(radius=2, stack=3):
            raise ValueError("Update the browser's PPO observation encoder first")
        net = agent.net
        layers = [net.encoder[1], net.encoder[3], net.policy, net.value]
        if [(layer.in_features, layer.out_features) for layer in layers] != [
            (1470, 128),
            (128, 128),
            (128, 5),
            (128, 1),
        ]:
            raise ValueError("Unexpected network dimensions")
        weights = torch.cat(
            [p.detach().flatten() for layer in layers for p in layer.parameters()]
        )
        weights.numpy().astype("<f4").tofile(DEST / f"{name}.bin")
    ppo = agent.cfg
    table = load(ROOT / "saved_models/q", "tom")
    if World(**table.cfg["active_world"]) != World(
        height=4, width=4, density=0, traps=0, doors=0, hole=False, cheese=1, limit=24
    ):
        raise ValueError(
            "The browser Q index expects an empty 4x4 arena with one pickup"
        )
    # All variable channels are one-hot. Pack Tom, Jerry and cheese into 12 bits.
    rows = np.zeros((4096, 5), dtype="<f4")
    for key, scores in table.table.items():
        board = np.frombuffer(key, dtype=np.uint8).reshape(10, 16)
        t, j, c = map(int, board[1:4].argmax(axis=1))
        rows[256 * t + 16 * j + c] = scores
    rows.tofile(DEST / "q.bin")
    maps = {
        name: {"steps": cfg["steps"], "maps": layouts(cfg)}
        for name, cfg in (("ppo", ppo), ("q", table.cfg))
    }
    (DEST / "boards.json").write_text(json.dumps(maps, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    export()
