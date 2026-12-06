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


class GreedyPlus:
    """A stronger greedy policy: the best split for each task on its own.

    For a given device speed, the split with the lowest delay makes every used
    node finish at the same time T. A node can finish a share x by time T if
        device:  busy + x C / f_loc <= T
        server:  busy_j + x C / f_j <= T  and  x D / r_j + x C / f_j <= T
    so we binary search for the smallest T at which the nodes together can take
    the whole task. This is done for ten device speeds (0.1 to 1.0 of max) and
    once with the device left out. Among the results that meet the deadline it
    keeps the one with the lowest energy; if none meets it, the lowest delay.

    It still looks at one task at a time and ignores how today's split changes
    the queues for later tasks.

    With give_up=True, a task that cannot meet its deadline in any option is
    run fully on the device at the lowest speed instead. It will be late
    anyway, so this saves energy and keeps the servers free for other tasks.
    This copies the behaviour TD3 learned in the harder scenarios.
    """

    freqs = np.round(np.arange(1, 11) / 10, 2)

    def __init__(self, give_up=False):
        self.give_up = give_up
        self.name = "greedy_plus_giveup" if give_up else "greedy_plus"

    def best_split(self, env, freq_frac, use_device=True):
        D, C, _ = env.task
        f_loc = freq_frac * env.f_dev_max
        busy_dev = env.dev_busy[env.dev]
        up = env.available
        r = np.where(up, env.rate, 1.0)
        per_share = D / r + C / env.f_srv  # seconds per unit share, upload plus compute

        def capacity(T):
            x = np.zeros(env.n_srv + 1)
            if use_device:
                x[0] = (T - busy_dev) * f_loc / C
            x[1:] = np.minimum((T - env.srv_busy) * env.f_srv / C, T / per_share)
            x[1:] = np.where(up, x[1:], 0.0)
            return np.clip(x, 0.0, 1.0)

        hi = 1.0
        while capacity(hi).sum() < 1.0 and hi < 1e6:
            hi *= 2.0
        lo = 0.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if capacity(mid).sum() >= 1.0:
                hi = mid
            else:
                lo = mid
        x = capacity(hi)
        if x.sum() <= 0:  # no server is up and the device is left out
            x = np.zeros(env.n_srv + 1)
            x[0] = 1.0
        return x / x.sum()

    def __call__(self, env, obs):
        options = [(f, True) for f in self.freqs if f >= env.min_freq_frac]
        options.append((1.0, False))
        best, best_key = None, None
        for f, use_dev in options:
            action = _action(self.best_split(env, f, use_dev), f, env.n_srv)
            split, freq = env.parse_action(action)
            res = env.evaluate(split, freq)
            # deadline met first, then lower energy; otherwise lower delay
            key = (0, res["energy"]) if res["success"] else (1, res["delay"])
            if best_key is None or key < best_key:
                best, best_key = action, key
        if self.give_up and best_key[0] == 1:
            split = np.zeros(env.n_srv + 1)
            split[0] = 1.0
            return _action(split, env.min_freq_frac, env.n_srv)
        return best


def all_baselines(seed=0):
    return [LocalOnly(), BestServer(), RandomSplit(seed), Greedy(), GreedyPlus(), GreedyPlus(give_up=True)]
