import json
from collections import Counter
from pathlib import Path

import numpy as np

from .agents import load
from .baselines import BOTS, act
from .env import ROLES, Pursuit
from .training import pad
from .viz import chart, comparison, draw


def sampling_rng(seed, player, enabled):
    if not enabled:
        return None
    if isinstance(player, str) or player.cfg["algorithm"] not in ("ppo", "sac"):
        raise ValueError("--sample requires a PPO or SAC checkpoint")
    return np.random.default_rng([seed, 1])


def move(env, obs, i, policy, rng=None):
    if isinstance(policy, str):
        return act(env, i, policy)
    scores = policy.values(pad(obs[i : i + 1], policy.cfg["shape"]))[0]
    if rng is not None:
        weights = np.exp(scores.astype(float) - scores.max())
        return int(rng.choice(len(scores), p=weights / weights.sum()))
    return int(scores.argmax())


def match(world, i, player, rival, seed, gif=None, sample=False):
    env = Pursuit(world, opponent=None)
    obs, _ = env.reset(seed=seed)
    rng = sampling_rng(seed, player, sample)
    frames = []
    while True:
        if gif:
            frames.append(draw(env, "tp", i=i))
        if env.reason:
            break
        actions = [0, 0]
        actions[i] = move(env, obs, i, player, rng)
        actions[1 - i] = move(env, obs, 1 - i, rival)
        obs, *_ = env.step(actions)
    if gif:
        frames[0].save(
            gif, save_all=True, append_images=frames[1:], duration=175, loop=0
        )
    counts = np.array(list(Counter(env.paths[i]).values()))
    probs = counts / counts.sum()
    capture = env.reason == "capture"
    completed = env.reason == "completion"
    win = capture == (i == 0)
    stall = counts.max() / counts.sum() >= 0.75 and env.t >= 8
    return {
        "win": int(win),
        "length": env.t,
        "capture": int(capture),
        "completion": int(completed),
        "cheese": 1 - len(env.cheese) / env.cfg.cheese,
        "timeout": int(env.reason == "timeout"),
        "stall": int(stall),
        "stall_win": int(win and stall),
        "active_win": int(win and not stall and (capture or completed)),
        "unique": len(counts),
        "entropy": float(-probs @ np.log2(probs)),
    }


def series(world, i, player, bot, seeds, sample=False):
    rows = [match(world, i, player, bot, s, sample=sample) for s in seeds]
    metrics = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
    rating = 1000.0
    for row in rows:
        rating += 24 * (row["win"] - 1 / (1 + 10 ** ((1000 - rating) / 400)))
    metrics["elo"] = rating
    return metrics


def evaluate(args):
    folder = Path(args.out)
    folder.mkdir(exist_ok=True, parents=True)
    player = load(args.checkpoint, args.role) if args.checkpoint else args.bot
    cfg = player.cfg if args.checkpoint else {}
    world = cfg.get("active_world", {})
    i = ROLES.index(args.role)
    seeds = range(args.seed, args.seed + args.episodes)
    if not seeds:
        raise ValueError("Need at least one episode")
    scores = {"player": 1000.0}
    results = {}
    opponents = {name: name for name in BOTS}
    for path in args.prior:
        rival = load(path, ROLES[1 - i])
        arena = Pursuit(world)
        if len(arena.moves) != rival.cfg["actions"] or any(
            a > b for a, b in zip(arena.single_obs.shape, rival.cfg["shape"])
        ):
            raise ValueError(f"Incompatible actions or input shape for prior {path}")
        opponents[path if path not in (*BOTS, "player") else f"prior/{path}"] = rival
    print("Opponent          Win   Steps Capture  Cheese Timeout Stall wins")
    for name, rival in opponents.items():
        scores[name] = 1000.0
        rows = []
        for k, seed in enumerate(seeds):
            row = match(
                world,
                i,
                player,
                rival,
                seed,
                folder / "replay.gif" if not k and name == "random" else None,
                sample=args.sample,
            )
            expected = 1 / (1 + 10 ** ((scores[name] - scores["player"]) / 400))
            delta = 24 * (row["win"] - expected)
            scores["player"] += delta
            scores[name] -= delta
            rows.append(row)
        m = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
        results[name] = m
        print(
            f"{name:16} {m['win']:5.1%} {m['length']:6.1f} {m['capture']:6.1%} {m['cheese']:7.1%} {m['timeout']:7.1%} {m['stall_win']:7.1%}"
        )
    elo = dict(sorted(scores.items(), key=lambda item: -item[1]))
    print("Elo", {k: round(v) for k, v in elo.items()})
    report = {"settings": vars(args), "results": results, "elo": elo}
    if args.checkpoint:
        start = cfg["seed"] + cfg["stage"] * cfg["workers"]
        train = series(
            world,
            i,
            player,
            "random",
            range(start, start + cfg["workers"]),
            sample=args.sample,
        )
        report.update(initial_maps=train, gap=train["win"] - results["random"]["win"])
        if hasattr(player, "export"):
            player.export(folder / "policy.pt")
            (folder / "policy.json").write_text(
                json.dumps(cfg | {"role": args.role}, indent=2)
            )
        if args.curve:
            curve = []
            for p in sorted(Path(args.checkpoint).glob("step-*")):
                policy = load(p, args.role)
                if not curve:
                    first = policy
                metrics = series(world, i, policy, "random", seeds, sample=args.sample)
                curve.append(dict(samples=policy.cfg["steps"], **metrics))
            report["curve"] = curve
            if curve:
                chart(curve, folder / "elo.png")
                env = Pursuit(world, opponent=None)
                env.reset(seed=args.seed)
                comparison(env, first, player, i, folder / "comparison.png")
                report["samples_to_target"] = next(
                    (r["samples"] for r in curve if r["elo"] >= args.target), None
                )
    (folder / "results.json").write_text(json.dumps(report, indent=2))
