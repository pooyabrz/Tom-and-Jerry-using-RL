from copy import copy
from heapq import heappop, heappush
from math import dist

BOTS = ("random", "greedy", "bfs", "astar", "threat", "minimax")


def route(env, i, kind="bfs"):
    start = env.pos[i]
    targets = env.cheese if i else {env.pos[1]}
    costs = {start: 0}
    queue = [(0, 0, start, [])]
    while queue:
        _, cost, p, path = heappop(queue)
        if cost > costs[p]:
            continue
        if p in targets:
            return path
        for a in range(len(env.moves)):
            q = env.destination(p, a, i)
            weight = 1
            if kind == "threat":
                weight += int(q in env.traps or q in env.doors)
                if i:
                    weight += max(0, 3 - dist(q, env.pos[0])) ** 2
            new = cost + weight
            if new >= costs.get(q, float("inf")):
                continue
            costs[q] = new

            def estimate(goal, q=q):
                direct = max(abs(q[0] - goal[0]), abs(q[1] - goal[1]))
                if i and env.hole:
                    return min(
                        direct,
                        (dist(q, env.hole[0]) + dist(env.hole[1], goal)) / 2**0.5,
                    )
                return direct

            h = 0 if kind == "bfs" else min(map(estimate, targets))
            heappush(queue, (new + h, new, q, path + [(a, q)]))
    return []


def search(env, i, depth=2, alpha=-float("inf"), beta=float("inf")):
    """Maximize worst-case simultaneous response with alpha-beta pruning."""
    best = (-float("inf"), 0)
    for a in range(len(env.moves)):
        worst = float("inf")
        for b in range(len(env.moves)):
            child = copy(env)
            child.pos = env.preview((b, a) if i else (a, b))
            t, j = child.pos
            child.cheese = env.cheese - {j}
            child.t += 1
            if t == j or child.pos == env.pos[::-1]:
                score = 1000 + depth
            elif not child.cheese:
                score = -1000 - depth
            elif child.t >= env.cfg.limit:
                score = -500
            elif depth > 1:
                child.frozen = [p in env.traps or p in env.doors for p in child.pos]
                child.traps = env.traps - set(child.pos)
                child.doors = env.doors - set(child.pos)
                score = search(child, i, depth - 1, alpha, min(beta, worst))[0] * (
                    1 - 2 * i
                )
            else:
                score = (
                    -dist(t, j)
                    + min(dist(j, g) for g in child.cheese)
                    + 10 * len(child.cheese)
                )
            worst = min(worst, score * (1 - 2 * i))
            if worst <= alpha:
                break
        if worst > best[0]:
            best = (worst, a)
        alpha = max(alpha, worst)
        if alpha >= beta:
            break
    return best


def act(env, i, kind):
    if kind == "random":
        return int(env.np_random.integers(len(env.moves)))
    if kind == "minimax":
        return search(env, i)[1]
    if kind == "greedy":
        goals = env.cheese if i else [env.pos[1]]
        return min(
            range(len(env.moves)),
            key=lambda a: min(
                dist(env.destination(env.pos[i], a, i), g) for g in goals
            ),
        )
    if kind not in BOTS:
        raise ValueError(kind)
    path = route(env, i, kind)
    return path[0][0] if path else 0
