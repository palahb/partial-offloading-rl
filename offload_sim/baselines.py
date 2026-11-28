"""Simple non-learning policies to compare against.

Every policy is a callable `policy(env, obs) -> action`. Some of them look at
the environment directly (server speeds, availability, the delay model), which
a learning agent cannot do. That makes them a fair reference, not a strawman.
"""
import numpy as np


def _action(split, freq, n_srv):
    a = np.zeros(n_srv + 2)
    a[: n_srv + 1] = split
    a[-1] = freq
    return a


class LocalOnly:
    name = "local_only"

    def __call__(self, env, obs):
        split = np.zeros(env.n_srv + 1)
        split[0] = 1.0
        return _action(split, 1.0, env.n_srv)


class BestServer:
    """Send the whole task to the fastest server that is still up."""

    name = "best_server"

    def __call__(self, env, obs):
        speeds = np.where(env.available, env.f_srv, -1.0)
        split = np.zeros(env.n_srv + 1)
        split[1 + int(np.argmax(speeds))] = 1.0
        return _action(split, 1.0, env.n_srv)


class RandomSplit:
    """Split drawn from Dirichlet(1), frequency drawn uniformly."""

    name = "random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, env, obs):
        split = self.rng.dirichlet(np.ones(env.n_srv + 1))
        freq = self.rng.uniform(env.min_freq_frac, 1.0)
        return _action(split, freq, env.n_srv)


class Greedy:
    """Try a few candidate splits and keep the one with the lowest delay.

    Candidates: fully local, each single server, an equal split over the device
    and all servers, an equal split over the servers only, and a split
    proportional to each node's CPU speed. Delays are computed with the
    environment's own model, so this policy knows the current queues and
    channel rates exactly. It always uses the max local frequency and ignores
    energy except to break ties.
    """

    name = "greedy"

    def candidates(self, env):
        n = env.n_srv + 1
        cands = []
        for k in range(n):
            s = np.zeros(n)
            s[k] = 1.0
            cands.append(s)
        cands.append(np.ones(n) / n)
        s = np.ones(n)
        s[0] = 0.0
        cands.append(s / s.sum())
        speed = np.concatenate([[env.f_dev_max], env.f_srv])
        cands.append(speed / speed.sum())
        return cands

    def __call__(self, env, obs):
        best, best_key = None, None
        for s in self.candidates(env):
            split, freq = env.parse_action(_action(s, 1.0, env.n_srv))
            res = env.evaluate(split, freq)
            key = (res["delay"], res["energy"])
            if best_key is None or key < best_key:
                best, best_key = s, key
        return _action(best, 1.0, env.n_srv)


def all_baselines(seed=0):
    return [LocalOnly(), BestServer(), RandomSplit(seed), Greedy()]
