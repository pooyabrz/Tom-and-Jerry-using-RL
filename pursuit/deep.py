import random
from collections import deque
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

try:
    from torch.jit import load as load_script
    from torch.jit import script
except ImportError:  # PyTorch 2.16 no longer re-exports these helpers.
    from torch.jit._script import script
    from torch.jit._serialization import load as load_script

from .agents import explore


class Network(nn.Module):
    def __init__(self, shape, n, dueling):
        super().__init__()
        self.dueling = dueling
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(int(np.prod(shape)), 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.policy = nn.Linear(128, n)
        self.value = nn.Linear(128, 1)

    def forward(self, x):
        features = self.encoder(x.float())
        a = self.policy(features)
        v = self.value(features)
        if self.dueling:
            a = v + a - a.mean(1, keepdim=True)
        return a, v.squeeze(1)


class SoftActorCritic(nn.Module):
    """Categorical policy with exact action expectations and two Q estimates."""

    def __init__(self, shape, n, alpha):
        super().__init__()
        self.actor = Network(shape, n, False)
        self.q1 = Network(shape, n, True)
        self.q2 = Network(shape, n, True)
        self.alpha = float(alpha)

    def forward(self, x):
        logits = self.actor(x)[0]
        logp = logits.log_softmax(1)
        q = torch.minimum(self.q1(x)[0], self.q2(x)[0])
        return logits, (logp.exp() * (q - self.alpha * logp)).sum(1)


class Inference(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)[0]


class Deep:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = cfg.get("device", "cpu")
        self.dqn = cfg["algorithm"] == "dqn"
        self.sac = cfg["algorithm"] == "sac"
        if not self.dqn and not self.sac and cfg["algorithm"] != "ppo":
            raise ValueError(cfg["algorithm"])
        self.net = Network(cfg["shape"], cfg["actions"], self.dqn).to(self.device)
        if self.sac:
            self.net = SoftActorCritic(
                cfg["shape"], cfg["actions"], cfg.get("alpha", 0.1)
            ).to(self.device)
        self.target = deepcopy(self.net).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg["lr"])
        self.memory = deque(maxlen=cfg.get("capacity", 20000))
        self.updates = 0

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device)

    @torch.no_grad()
    def values(self, x):
        return self.net(self.tensor(x))[0].cpu().numpy()

    @torch.no_grad()
    def critic(self, x):
        return self.net(self.tensor(x))[1].cpu().numpy()

    def choose(self, x, epsilon):
        if self.dqn:
            return explore(self.values(x), epsilon)
        with torch.no_grad():
            return (
                Categorical(logits=self.net(self.tensor(x))[0]).sample().cpu().numpy()
            )

    def optimize(self, loss):
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
        self.optimizer.step()

    def update(self, x, a, r, y, done, next_actions):
        # Vector buffers may be reused by the environment.
        self.memory.extend(zip(x.copy(), a, r, y.copy(), done))
        batch = self.cfg.get("batch", 64)
        if len(self.memory) < batch:
            return
        samples = random.sample(self.memory, batch)
        s, k, reward, nxt, end = [self.tensor(np.stack(col)) for col in zip(*samples)]
        if self.sac:
            return self.soft_update(s, k, reward, nxt, end)
        with torch.no_grad():
            action = self.net(nxt)[0].argmax(1, keepdim=True)
            future = self.target(nxt)[0].gather(1, action).squeeze(1)
            target = reward.float() + self.cfg["gamma"] * (~end) * future
        q = self.net(s)[0].gather(1, k.long()[:, None]).squeeze(1)
        self.optimize(nn.functional.smooth_l1_loss(q, target))
        self.updates += 1
        if self.updates % self.cfg.get("sync", 200) == 0:
            self.target.load_state_dict(self.net.state_dict())

    def soft_update(self, s, k, reward, nxt, end):
        net = self.net
        with torch.no_grad():
            logp = net.actor(nxt)[0].log_softmax(1)
            q = torch.minimum(self.target.q1(nxt)[0], self.target.q2(nxt)[0])
            future = (logp.exp() * (q - net.alpha * logp)).sum(1)
            target = reward.float() + self.cfg["gamma"] * (~end) * future
        q1, q2 = net.q1(s)[0], net.q2(s)[0]
        logp = net.actor(s)[0].log_softmax(1)
        actor = (
            (logp.exp() * (net.alpha * logp - torch.minimum(q1, q2).detach()))
            .sum(1)
            .mean()
        )
        critics = sum(
            (q.gather(1, k.long()[:, None]).squeeze(1) - target).square().mean()
            for q in (q1, q2)
        )
        self.optimize(actor + critics)
        with torch.no_grad():
            for fixed, online in zip(self.target.parameters(), net.parameters()):
                fixed.lerp_(online, self.cfg.get("tau", 0.005))

    def rollout(self, steps):
        # Compute GAE before flattening time and worker axes.
        s, a, r, y, done = [self.tensor(np.stack(col)) for col in zip(*steps)]
        x = s.flatten(0, 1)
        a = a.flatten()
        with torch.no_grad():
            logits, v = self.net(x)
            old = Categorical(logits=logits).log_prob(a)
            discount = self.cfg["gamma"] * (~done)
            delta = (
                r.float()
                + discount * self.net(y.flatten(0, 1))[1].view_as(r)
                - v.view_as(r)
            )
            for t in reversed(range(len(delta) - 1)):
                delta[t] += discount[t] * 0.95 * delta[t + 1]
            adv = delta.flatten()
            returns = adv + v
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        for _ in range(4):
            for idx in torch.randperm(len(a), device=self.device).split(
                self.cfg.get("batch", 64)
            ):
                scores, value = self.net(x[idx])
                policy = Categorical(logits=scores)
                ratio = (policy.log_prob(a[idx]) - old[idx]).exp()
                gain = torch.minimum(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx])
                self.optimize(
                    -gain.mean()
                    + 0.5 * (value - returns[idx]).square().mean()
                    - 0.01 * policy.entropy().mean()
                )

    def save(self, path):
        torch.save(self.net.state_dict(), path)

    def restore(self, path):
        self.net.load_state_dict(
            torch.load(path, map_location=self.device, weights_only=True)
        )

    def export(self, path):
        script(Inference(deepcopy(self.net).cpu().eval())).save(str(path))


class Exported:
    def __init__(self, path, role):
        import json

        self.cfg = json.loads(path.with_suffix(".json").read_text())
        if role != self.cfg["role"]:
            raise ValueError("Choose the exported policy's role")
        self.policy = load_script(str(path), map_location="cpu").eval()

    @torch.no_grad()
    def values(self, x):
        return self.policy(torch.as_tensor(x)).numpy()

    @torch.no_grad()
    def critic(self, x):
        return self.policy.net(torch.as_tensor(x))[1].numpy()
