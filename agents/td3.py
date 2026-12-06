"""TD3 (Fujimoto et al., 2018) with an output head for the constrained split.

The actor produces raw outputs z of size M+2. The head turns them into a valid
action:
- "softmax":   split = softmax(z[:M+1]), freq = sigmoid(z[-1])
- "normalize": split = sigmoid(z[:M+1]) / sum, freq = sigmoid(z[-1])
  (the post-hoc normalisation variant, kept for the ablation)
- "dirichlet": as in D3PG (Ale et al., 2022), z[:M+1] gives Dirichlet
  concentrations alpha = exp(z) + eps. During training the split is a sample
  from Dir(alpha), which is the exploration for the split; for evaluation the
  split is the mean alpha / sum(alpha). freq = sigmoid(z[-1]) as before.

Exploration noise is added to z before the head, so the noisy action is still
a valid split (for the Dirichlet head only the frequency output gets this
noise). The critic always sees the final action, not z.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(inp, out, hidden):
    layers, d = [], inp
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


def apply_head(z, n_split, head, sample=False):
    logits, f = z[..., :n_split], z[..., n_split:]
    if head == "dirichlet":
        # clamp so exp() stays finite; eps keeps every concentration positive
        alpha = torch.exp(logits.clamp(-5.0, 8.0)) + 1e-3
        if sample:
            # rsample lets the actor gradient flow through the sampled split
            split = torch.distributions.Dirichlet(alpha).rsample()
            split = split.clamp_min(1e-8)
            split = split / split.sum(dim=-1, keepdim=True)
        else:
            split = alpha / alpha.sum(dim=-1, keepdim=True)
    elif head == "softmax":
        split = torch.softmax(logits, dim=-1)
    elif head == "normalize":
        s = torch.sigmoid(logits)
        split = s / (s.sum(dim=-1, keepdim=True) + 1e-8)
    else:
        raise ValueError(f"unknown head {head}")
    return torch.cat([split, torch.sigmoid(f)], dim=-1)


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden, head):
        super().__init__()
        self.net = mlp(obs_dim, act_dim, hidden)
        self.n_split = act_dim - 1
        self.head = head

    def raw(self, obs):
        return self.net(obs)

    def forward(self, obs, noise_std=0.0, noise_clip=None, sample=None):
        """sample: draw the Dirichlet split (default: only when noise is on)."""
        z = self.net(obs)
        if noise_std > 0:
            eps = torch.randn_like(z) * noise_std
            if noise_clip is not None:
                eps = eps.clamp(-noise_clip, noise_clip)
            if self.head == "dirichlet":
                eps[..., : self.n_split] = 0.0  # the Dirichlet sample explores the split
            z = z + eps
        if sample is None:
            sample = noise_std > 0
        return apply_head(z, self.n_split, self.head, sample=sample)


class Critic(nn.Module):
    """Two Q networks, as in TD3."""

    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, 1, hidden)
        self.q2 = mlp(obs_dim + act_dim, 1, hidden)

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, size):
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.act = np.zeros((size, act_dim), np.float32)
        self.rew = np.zeros((size, 1), np.float32)
        self.next_obs = np.zeros((size, obs_dim), np.float32)
        self.done = np.zeros((size, 1), np.float32)
        self.size, self.ptr, self.full = size, 0, False

    def add(self, o, a, r, o2, d):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.next_obs[i], self.done[i] = o, a, r, o2, d
        self.ptr = (self.ptr + 1) % self.size
        self.full = self.full or self.ptr == 0

    def __len__(self):
        return self.size if self.full else self.ptr

    def sample(self, batch):
        idx = np.random.randint(0, len(self), size=batch)
        return tuple(torch.from_numpy(x[idx]) for x in
                     (self.obs, self.act, self.rew, self.next_obs, self.done))


class TD3:
    def __init__(self, obs_dim, act_dim, cfg):
        hidden = cfg["hidden"]
        self.head = cfg["head"]
        self.actor = Actor(obs_dim, act_dim, hidden, self.head)
        self.critic = Critic(obs_dim, act_dim, hidden)
        self.actor_t = copy.deepcopy(self.actor)
        self.critic_t = copy.deepcopy(self.critic)
        self.a_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg["actor_lr"])
        self.c_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg["critic_lr"])
        self.gamma = cfg["gamma"]
        self.tau = cfg["tau"]
        self.expl_noise = cfg["expl_noise"]
        self.target_noise = cfg["target_noise"]
        self.noise_clip = cfg["noise_clip"]
        self.policy_delay = cfg["policy_delay"]
        self.n_updates = 0

    @torch.no_grad()
    def act(self, obs, explore=True):
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        std = self.expl_noise if explore else 0.0
        return self.actor(o, noise_std=std).squeeze(0).numpy()

    def policy(self, env, obs):
        """Deterministic policy with the same signature as the baselines."""
        return self.act(obs, explore=False)

    def update(self, buffer, batch_size):
        o, a, r, o2, d = buffer.sample(batch_size)
        with torch.no_grad():
            # target policy smoothing: noise on the raw outputs of the target actor
            a2 = self.actor_t(o2, noise_std=self.target_noise, noise_clip=self.noise_clip)
            q1_t, q2_t = self.critic_t(o2, a2)
            y = r + self.gamma * (1 - d) * torch.min(q1_t, q2_t)
        q1, q2 = self.critic(o, a)
        c_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.c_opt.zero_grad()
        c_loss.backward()
        self.c_opt.step()

        info = {"critic_loss": c_loss.item()}
        self.n_updates += 1
        if self.n_updates % self.policy_delay == 0:
            # for the Dirichlet head the actor is judged on sampled splits,
            # so it can also learn how much to explore; other heads ignore this
            q1_pi, _ = self.critic(o, self.actor(o, sample=True))
            a_loss = -q1_pi.mean()
            self.a_opt.zero_grad()
            a_loss.backward()
            self.a_opt.step()
            self._soft_update(self.actor, self.actor_t)
            self._soft_update(self.critic, self.critic_t)
            info["actor_loss"] = a_loss.item()
        return info

    @torch.no_grad()
    def _soft_update(self, net, target):
        for p, pt in zip(net.parameters(), target.parameters()):
            pt.mul_(1 - self.tau).add_(self.tau * p)

    def save(self, path):
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}, path)

    def load(self, path):
        ckpt = torch.load(path)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.actor_t = copy.deepcopy(self.actor)
        self.critic_t = copy.deepcopy(self.critic)
