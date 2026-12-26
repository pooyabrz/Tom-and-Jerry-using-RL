from collections import deque
from copy import copy

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .baselines import route
from .training import pad

COLORS = ("#ff7868", "#54e5c1")


def probe(env, agent, i):
    ghost = copy(env)
    points = sorted(env.cells - env.walls)
    samples = []
    for p in points:
        ghost.pos = (env.pos[0], p) if i else (p, env.pos[1])
        ghost.frames = deque(maxlen=env.cfg.stack)
        obs = ghost.observe()
        samples.append(obs if env.opponent else obs[i])
    x = pad(np.stack(samples), agent.cfg["shape"])
    scores = agent.values(x)
    values = (
        agent.critic(x) if agent.cfg["algorithm"] in ("ppo", "sac") else scores.max(1)
    )
    scale = max(abs(values).max(), 1e-6)
    return dict(zip(points, zip(values / scale, scores.argmax(1))))


def draw(env, overlays="t", agent=None, i=0):
    s = 64
    w, h = s * env.cfg.width, s * env.cfg.height
    im = Image.new("RGB", (w + 24, h + 84), "#0d1523")
    pen = ImageDraw.Draw(im)

    def label(x, y, text, color, size=14, anchor="mm"):
        pen.text(
            (x, y), text, font=ImageFont.load_default(size), fill=color, anchor=anchor
        )

    def center(p):
        return (12 + s * p[1] + 32, 48 + s * p[0] + 32)

    def box(x, y, r):
        return x - r, y - r, x + r, y + r

    label(14, 24, "PURSUIT", "#f8fafc", 16, "lm")
    label(w + 10, 24, f"{env.t:03} / {env.cfg.limit}", "#9eb5ce", 14, "rm")
    field = probe(env, agent, i) if agent and set("ha") & set(overlays) else {}
    for p in env.cells:
        x, y = center(p)
        color = "#394a60" if p in env.walls else "#182638"
        if p in field and "h" in overlays:
            v = field[p][0]
            color = (
                24 + int(137 * max(0, -v)),
                38 + int(118 * max(0, v)),
                56 + int(50 * abs(v)),
            )
        pen.rounded_rectangle(box(x, y, 30), 7, color)
        if p in env.walls:
            pen.line((x - 16, y, x + 16, y), "#51637a", 3)
    if "t" in overlays:
        for path, color in zip(env.paths, COLORS):
            for p in path[-10:-1]:
                pen.ellipse(box(*center(p), 4), color)
    if "p" in overlays and not env.reason:
        line = [center(env.pos[i])] + [center(p) for _, p in route(env, i)]
        if len(line) > 1:
            pen.line(line, "#aebede", 2)
    for p in env.cheese:
        x, y = center(p)
        pen.polygon([(x - 14, y + 10), (x, y - 14), (x + 14, y + 10)], "#ffcf57")
        pen.ellipse(box(x - 1, y + 3, 3), "#bf7924")
    for p in env.traps:
        label(*center(p), "X", "#eb86bf", 23)
    for p in env.doors:
        pen.rectangle(box(*center(p), 14), outline="#cb9665", width=4)
    for p, c in zip(env.hole, "AB"):
        pen.ellipse(box(*center(p), 16), outline="#bfaaff", width=3)
        label(*center(p), c, "#d5caff")
    for k, p in enumerate(env.pos):
        x, y = center(p)
        pen.ellipse(
            box(x, y, 19),
            COLORS[k],
            outline="white" if env.frozen[k] else None,
            width=3,
        )
        label(x, y, "TJ"[k], "#102134", 20)
    if "a" in overlays:
        for p, (_, a) in field.items():
            x, y = center(p)
            x += 19
            y -= 19
            dy, dx = env.moves[a]
            pen.line((x - dx * 6, y - dy * 6, x + dx * 6, y + dy * 6), "white", 2)
            if dx or dy:
                pen.polygon(
                    [
                        (x + dx * 8, y + dy * 8),
                        (x + dy * 4, y - dx * 4),
                        (x - dy * 4, y + dx * 4),
                    ],
                    "white",
                )
            else:
                pen.ellipse(box(x, y, 3), "white")
    label(14, h + 64, env.reason.upper() or "IN PLAY", "#a1bbd6", 13, "lm")
    label(
        w + 10,
        h + 64,
        f"Cheese  {env.cfg.cheese - len(env.cheese)} / {env.cfg.cheese}",
        "#ffcf57",
        13,
        "rm",
    )
    return im


def comparison(env, first, last, i, path):
    frames = [draw(env, "ha", a, i) for a in (first, last)]
    w, h = frames[0].size
    image = Image.new("RGB", (2 * w + 8, h + 32), "#080f1b")
    pen = ImageDraw.Draw(image)
    for k, (frame, agent) in enumerate(zip(frames, (first, last))):
        x = k * (w + 8)
        image.paste(frame, (x, 32))
        pen.text(
            (x + 12, 8),
            f"{agent.cfg['steps']:,} samples",
            font=ImageFont.load_default(15),
            fill=COLORS[k],
        )
    image.save(path)


def chart(rows, path):
    image = Image.new("RGB", (720, 320), "#0d1523")
    pen = ImageDraw.Draw(image)
    font = ImageFont.load_default(15)
    pen.text(
        (24, 18), "Checkpoint Elo vs Random   /   fixed seeds", font=font, fill="white"
    )
    low = min(1000, min(r["elo"] for r in rows)) - 10
    high = max(1000, max(r["elo"] for r in rows)) + 10

    def y(rating):
        return 250 - 190 * (rating - low) / (high - low)

    for value in (low, 1000, high):
        pen.line((74, y(value), 680, y(value)), fill="#42536b")
        pen.text(
            (60, y(value)), str(round(value)), font=font, fill="white", anchor="rm"
        )
    points = [
        (74 + 606 * r["samples"] / rows[-1]["samples"], y(r["elo"])) for r in rows
    ]
    if len(points) > 1:
        pen.line(points, fill=COLORS[1], width=3)
    for x, v in points:
        pen.ellipse((x - 3, v - 3, x + 3, v + 3), fill=COLORS[1])
    pen.text((74, 275), "0", font=font, fill="white")
    pen.text(
        (680, 275),
        f"{rows[-1]['samples']:,} samples",
        font=font,
        fill="white",
        anchor="ra",
    )
    image.save(path)
