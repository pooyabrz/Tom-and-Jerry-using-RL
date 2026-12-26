import json
import random
from contextlib import closing
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import numpy as np

from .agents import create, load
from .env import ROLES, Pursuit, World


def pad(x, shape):
    if tuple(x.shape[-3:]) == tuple(shape):
        return x
    if any(a > b for a, b in zip(x.shape[-3:], shape)):
        raise ValueError("Checkpoint input shape is too small for this world")
    return np.pad(
        x, [(0, 0)] * (x.ndim - 3) + [(0, b - a) for a, b in zip(x.shape[-3:], shape)]
    )


def save(folder, cfg, agents):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(cfg, indent=2))
    for i, agent in agents.items():
        agent.save(folder / ROLES[i])


class Pool:
    """Per-role historical opponents. Sample more often where the learner loses."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = []

    def push(self, path):
        self.entries.append(
            ([load(path, r) for r in ROLES], np.ones(2), np.full(2, 2.0))
        )
        self.entries = self.entries[-self.capacity :]

    def sample(self, i):
        weights = [0.01 + (1 - w[i] / n[i]) ** 2 for _, w, n in self.entries]
        return random.choices(self.entries, weights)[0]


def train(config, out):
    path = Path(config)
    cfg = json.loads(path.read_text())
    out = Path(out)
    defaults = {
        "device": "cpu",
        "threads": 1,
        "async": False,
        "tensorboard": False,
        "pool": 6,
        "snapshot": 500,
        "batch": 64,
        "capacity": 20000,
        "sync": 200,
        "horizon": 64,
        "epsilon": 1.0,
        "epsilon_end": 0.05,
        "alpha": 0.1,
        "tau": 0.005,
    }
    cfg = defaults | cfg
    if not cfg["stages"] or any(s["steps"] <= 0 for s in cfg["stages"]):
        raise ValueError("Supply stages with positive sample budgets")
    if any(
        cfg.get(k, 1) < 1
        for k in ("workers", "pool", "snapshot", "batch", "horizon", "sync")
    ):
        raise ValueError("Worker, pool, batch and interval sizes must be positive")
    out.mkdir(parents=True, exist_ok=False)
    cfg.setdefault("seed", 42)
    cfg.setdefault("gamma", 0.99)
    cfg.setdefault("role", "tom")
    cfg.setdefault("opponent", "random")
    cfg.setdefault("workers", 1)
    cfg["world"] = asdict(World(**cfg.get("world", {})))
    cfg.setdefault("lr", 0.15 if cfg["algorithm"] in ("q", "sarsa") else 0.0003)
    if isinstance(cfg.get("rewards"), str):
        cfg["rewards"] = json.loads((path.parent / cfg["rewards"]).read_text())
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    writer = None
    if cfg["algorithm"] in ("dqn", "ppo", "sac") or cfg.get("tensorboard"):
        import torch

        torch.manual_seed(seed)
        torch.set_num_threads(cfg.get("threads", 1))
        if cfg.get("tensorboard"):
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(str(out))
    stages = cfg["stages"]
    worlds = [cfg["world"] | s.get("world", {}) for s in stages]
    probes = [Pursuit(w) for w in worlds]
    cfg["shape"] = list(map(max, zip(*(e.single_obs.shape for e in probes))))
    cfg["actions"] = len(probes[0].moves)
    if any(e.moves != probes[0].moves for e in probes):
        raise ValueError("Keep movement fixed across stages")
    focal = ROLES.index(cfg["role"])
    modes = [s.get("opponent", cfg["opponent"]) for s in stages]
    joint = {"self", "pfsp"}
    agents = {
        i: create(cfg) for i in range(2) if i == focal or joint.intersection(modes)
    }
    workers = cfg["workers"]
    if "pfsp" in modes and workers < 2:
        raise ValueError("PFSP needs at least two workers")
    pool = Pool(cfg.get("pool", 6))
    total = 0
    start = perf_counter()
    try:
        with (out / "metrics.jsonl").open("w", buffering=1) as log:
            for stage, (spec, world, mode) in enumerate(zip(stages, worlds, modes)):
                cfg.update(active_world=world, stage=stage, steps=total)
                save(out, cfg, agents)
                if mode == "pfsp":
                    pool.push(out)
                factory = partial(
                    Pursuit,
                    world,
                    cfg["role"],
                    None if mode in joint else mode,
                    cfg.get("rewards"),
                )
                vector = (
                    gym.vector.AsyncVectorEnv
                    if cfg.get("async")
                    else gym.vector.SyncVectorEnv
                )
                with closing(
                    vector([factory] * workers, autoreset_mode="SameStep")
                ) as env:
                    total, episodes = run_stage(
                        env,
                        stage,
                        spec,
                        mode,
                        cfg,
                        agents,
                        pool,
                        out,
                        total,
                        log,
                        writer,
                        start,
                    )
                save(out, cfg, agents)
                print(
                    f"Stage {stage + 1} • {total} samples • {episodes} episodes • {total / (perf_counter() - start):.0f} samples/s"
                )
    finally:
        if writer:
            writer.close()


def run_stage(
    env, stage, spec, mode, cfg, agents, pool, out, total, log, writer, start
):
    seed = cfg["seed"]
    workers = cfg["workers"]
    focal = ROLES.index(cfg["role"])
    joint = {"self", "pfsp"}
    obs, _ = env.reset(seed=seed + stage * workers)
    indices = {i: np.arange(workers) for i in agents if mode in joint or i == focal}
    if mode == "pfsp":
        indices = {i: np.arange(i, workers, 2) for i in range(2)}
        rivals = [pool.sample(k % 2) for k in range(workers)]
    returns = np.zeros((workers, 2))
    history = []
    pending = {}
    trajectories = {i: [] for i in indices}

    def inputs(batch, i):
        x = batch[indices[i]]
        return pad(x[:, i] if mode in joint else x, cfg["shape"])

    rounds = (spec["steps"] + workers - 1) // workers
    for tick in range(1, rounds + 1):
        eps = max(
            cfg.get("epsilon_end", 0.05),
            cfg.get("epsilon", 1) * (1 - (tick - 1) / rounds),
        )

        actions = np.zeros((workers, 2), dtype=int)
        for i, idx in indices.items():
            actions[idx, i] = (
                pending.pop(i)
                if i in pending
                else agents[i].choose(inputs(obs, i), eps)
            )
        if mode == "pfsp":
            for k, (bots, _, _) in enumerate(rivals):
                j = 1 - k % 2
                actions[k, j] = (
                    bots[j].values(pad(obs[k : k + 1, j], cfg["shape"])).argmax()
                )
        new, _, term, trunc, info = env.step(
            actions if mode in joint else actions[:, focal]
        )
        done = term | trunc
        rewards = info["rewards"].copy()
        if done.any():
            rewards[done] = info["final_info"]["rewards"][done]
        returns += rewards
        total += workers
        for k in np.flatnonzero(done):
            reason = info["final_info"]["reason"][k]
            i = int(k % 2) if mode == "pfsp" else focal
            win = int((reason == "capture") == (i == 0))
            if mode == "pfsp":
                _, w, n = rivals[k]
                w[i] += win
                n[i] += 1
                rivals[k] = pool.sample(i)
            history.append(win)
            row = {
                "stage": stage,
                "steps": total,
                "role": ROLES[i],
                "reason": str(reason),
                "win": win,
                "length": int(info["final_info"]["steps"][k]),
                "reward": float(returns[k, i]),
                "sps": total / (perf_counter() - start),
            }
            log.write(json.dumps(row) + "\n")
            if writer:
                for key in ("win", "reward", "length", "sps"):
                    writer.add_scalar(ROLES[i] + "/" + key, row[key], total)
            returns[k] = 0
        window = spec.get("window", 100)
        stop = tick == rounds or (
            "win_rate" in spec
            and len(history) >= window
            and np.mean(history[-window:]) >= spec["win_rate"]
        )
        for i, idx in indices.items():
            batch = (
                inputs(obs, i),
                actions[idx, i],
                rewards[idx, i],
                inputs(new, i),
                done[idx],
            )
            if cfg["algorithm"] == "ppo":
                trajectories[i].append(batch)
                if stop or tick % cfg.get("horizon", 64) == 0:
                    agents[i].rollout(trajectories[i])
                    trajectories[i].clear()
            else:
                if cfg["algorithm"] == "sarsa":
                    pending[i] = agents[i].choose(batch[3], eps)
                agents[i].update(*batch, pending.get(i))
        obs = new
        if stop or tick % cfg.get("snapshot", 500) == 0:
            cfg["steps"] = total
            snapshot = out / f"step-{total:09}"
            save(snapshot, cfg, agents)
            if mode == "pfsp":
                pool.push(snapshot)
        if stop:
            break
    return total, len(history)
