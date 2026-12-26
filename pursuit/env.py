from collections import deque
from dataclasses import dataclass
from math import dist

import gymnasium as gym
import numpy as np
from gymnasium import spaces

MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
ROLES = ("tom", "jerry")


@dataclass(frozen=True)
class World:
    height: int = 7
    width: int = 7
    density: float = 0.15
    cheese: int = 2
    traps: int = 1
    hole: bool = True
    doors: int = 1
    diagonal: bool = False
    stay: bool = True
    radius: int | None = None
    stack: int = 1
    limit: int = 80
    tom_period: int = 1


def add(p, d):
    return p[0] + d[0], p[1] + d[1]


def connected(cells):
    seen = set()
    queue = [next(iter(cells))]
    while queue:
        p = queue.pop()
        if p in seen:
            continue
        seen.add(p)
        queue.extend(add(p, d) for d in MOVES[:4] if add(p, d) in cells)
    return seen == cells


class Pursuit(gym.Env):
    """Simultaneous moves. In joint mode the Gym reward is the focal role's."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 6}  # noqa: RUF012

    def __init__(
        self, world=None, role="tom", opponent="random", rewards=None, render_mode=None
    ):
        self.cfg = c = World(**(world or {}))
        self.role = ROLES.index(role)
        self.opponent = opponent
        self.rewards = rewards
        self.render_mode = render_mode
        if render_mode not in (None, "rgb_array"):
            raise ValueError(render_mode)
        self.cells = {(y, x) for y in range(c.height) for x in range(c.width)}
        self.count = 2 + c.cheese + c.traps + 2 * c.hole + c.doors
        if (
            min(c.height, c.width, c.cheese, c.stack, c.limit, c.tom_period) < 1
            or min(c.traps, c.doors) < 0
            or not 0 <= c.density < 1
            or len(self.cells) - int(len(self.cells) * c.density) < self.count
            or (c.radius is not None and c.radius < 0)
        ):
            raise ValueError("Invalid world or insufficient floor space")
        self.moves = MOVES[: 8 if c.diagonal else 4] + (((0, 0),) if c.stay else ())
        self.single_action = spaces.Discrete(len(self.moves))
        shape = (c.height, c.width) if c.radius is None else (2 * c.radius + 1,) * 2
        self.single_obs = spaces.Box(0, 1, (10 * c.stack, *shape), np.uint8)
        self.action_space = (
            self.single_action
            if opponent
            else spaces.MultiDiscrete([len(self.moves)] * 2)
        )
        self.observation_space = (
            self.single_obs
            if opponent
            else spaces.Box(0, 1, (2, *self.single_obs.shape), np.uint8)
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        c = self.cfg
        # Removing only non-articulation points keeps all floor connected.
        floor = self.cells.copy()
        target = len(floor) - int(len(floor) * c.density)
        while len(floor) > target:
            for p in self.np_random.permutation(sorted(floor)).tolist():
                if len(floor) == target:
                    break
                candidate = floor - {tuple(p)}
                if connected(candidate):
                    floor = candidate
        self.walls = self.cells - floor
        tiles = deque(map(tuple, self.np_random.permutation(sorted(floor)).tolist()))
        self.hole = ()
        if c.hole:
            entrance = next(p for p in tiles if connected(floor - {p}))
            tiles.remove(entrance)
            self.hole = (entrance, tiles.pop())
        self.pos = (tiles.pop(), tiles.pop())
        self.cheese = {tiles.pop() for _ in range(c.cheese)}
        self.traps = {tiles.pop() for _ in range(c.traps)}
        self.doors = {tiles.pop() for _ in range(c.doors)}
        self.t = 0
        self.frozen = [False, False]
        self.paths = [[p] for p in self.pos]
        self.hits = [0, 0]
        self.length = [0, 0]
        self.frames = deque(maxlen=c.stack)
        self.reason = ""
        return self.observe(), self.info()

    def destination(self, p, a, i):
        q = add(p, self.moves[a])
        if q not in self.cells or q in self.walls:
            return p
        return self.hole[1] if i and self.hole and q == self.hole[0] else q

    def preview(self, actions):
        result = []
        for i, (p, a) in enumerate(zip(self.pos, actions)):
            if self.frozen[i] or (not i and self.t % self.cfg.tom_period):
                result.append(p)
            else:
                result.append(self.destination(p, a, i))
        return tuple(result)

    def step(self, action):
        if self.reason:
            raise gym.error.ResetNeeded("Episode ended")
        if not self.action_space.contains(action):
            raise ValueError(action)
        if self.opponent:
            from .baselines import act

            actions = [int(action)] * 2
            actions[1 - self.role] = act(self, 1 - self.role, self.opponent)
        else:
            actions = action
        old = self.pos
        self.pos = self.preview(actions)
        self.t += 1
        caught = self.pos[0] == self.pos[1] or self.pos == old[::-1]
        pickup = not caught and self.pos[1] in self.cheese
        if pickup:
            self.cheese.remove(self.pos[1])
        self.reason = (
            "capture"
            if caught
            else "completion"
            if not self.cheese
            else "timeout"
            if self.t >= self.cfg.limit
            else ""
        )
        delta = dist(*old) - dist(*self.pos)
        values = []
        for i, p in enumerate(self.pos):
            moved = p != old[i]
            self.length[i] += int(moved)
            broken = p in self.doors
            self.doors.discard(p)
            self.frozen[i] = broken or p in self.traps
            hit = p in self.traps
            self.hits[i] += int(hit)
            self.traps.discard(p)
            path = self.paths[i]
            back = moved and len(path) > 1 and p == path[-2]
            path.append(p)
            profile = (
                self.rewards[ROLES[i]]
                if self.rewards
                else (
                    {"capture": 10, "completion": -10, "timeout": -2}
                    if i == 0
                    else {"capture": -10, "completion": 10, "timeout": 2}
                )
            )
            values.append(
                float(
                    profile.get(self.reason, 0)
                    + profile.get("step", 0)
                    + profile.get("distance", 0) * delta * (1 - 2 * i)
                    + profile.get("pickup", 0) * pickup
                    + profile.get("trap", 0) * hit
                    + profile.get("backtrack", 0) * back
                    + profile.get("idle", 0) * (not moved)
                )
            )
        return (
            self.observe(),
            values[self.role],
            self.reason in ("capture", "completion"),
            self.reason == "timeout",
            self.info(values),
        )

    def info(self, values=(0.0, 0.0)):
        return {
            "reason": self.reason,
            "steps": self.t,
            "cheese": self.cfg.cheese - len(self.cheese),
            "traps": np.array(self.hits),
            "path_length": np.array(self.length),
            "rewards": np.array(values),
        }

    def board(self):
        c = self.cfg
        b = np.zeros((10, c.height, c.width), np.uint8)
        for k, points in enumerate(
            (
                self.walls,
                self.pos[:1],
                self.pos[1:],
                self.cheese,
                self.traps,
                self.hole[:1],
                self.hole[1:],
                self.doors,
            )
        ):
            for p in points:
                b[k][p] = 1
        b[8:] = np.array(
            [self.frozen[0] or self.t % c.tom_period != 0, self.frozen[1]]
        )[:, None, None]
        return b

    def observe(self):
        b = self.board()
        r = self.cfg.radius
        if r is None:
            pair = np.stack([b, b])
        else:
            pad = np.pad(b, ((0, 0), (r, r), (r, r)))
            pad[0] = np.pad(b[0], r, constant_values=1)
            pair = np.stack(
                [pad[:, y : y + 2 * r + 1, x : x + 2 * r + 1] for y, x in self.pos]
            )
            for i in range(2):
                if not pair[i, 2 - i].any():
                    pair[i, 9 - i] = 0
        self.frames.append(pair)
        while len(self.frames) < self.cfg.stack:
            self.frames.append(pair)
        obs = np.concatenate(self.frames, axis=1)
        return obs[self.role] if self.opponent else obs

    def render(self):
        if self.render_mode:
            from .viz import draw

            return np.asarray(draw(self))
