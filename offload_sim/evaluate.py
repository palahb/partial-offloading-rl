"""Run a policy for a few episodes and collect the metrics we report."""
import numpy as np


def eval_seeds(seed, n_episodes):
    """Episode seeds used for evaluation run `seed`.

    Baselines and trained agents use the same list for the same seed, so they
    are compared on exactly the same task and channel sequences.
    """
    return [100_000 + seed * 1000 + i for i in range(n_episodes)]


def run_episode(env, policy, episode_seed):
    obs, _ = env.reset(seed=episode_seed)
    done = False
    ret, succ, energy, n = 0.0, 0, 0.0, 0
    delays = []
    while not done:
        action = policy(env, obs)
        obs, r, term, trunc, info = env.step(action)
        done = term or trunc
        ret += r
        succ += info["success"]
        delays.append(info["delay"])
        energy += info["energy"]
        n += 1
    return {
        "return": ret,
        "success_rate": succ / n,
        "avg_delay": float(np.mean(delays)),
        # tail delay: 95% of the tasks in the episode finish within this time
        "p95_delay": float(np.percentile(delays, 95)),
        "avg_energy": energy / n,
    }


def run_episodes(env, policy, episode_seeds):
    rows = [run_episode(env, policy, s) for s in episode_seeds]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
