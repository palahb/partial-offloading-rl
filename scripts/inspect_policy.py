"""Summarise what a policy actually does: average split, frequency, how often
it splits a task, and how its successes compare with greedy on the same tasks.

Example:
    python scripts/inspect_policy.py --run results/train/stable_softmax_seed0
"""
import argparse
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agents.td3 import TD3  # noqa: E402
from offload_sim import load_config, make_env  # noqa: E402
from offload_sim.baselines import Greedy  # noqa: E402
from offload_sim.evaluate import eval_seeds  # noqa: E402


def rollout(env, policy, seeds):
    splits, freqs, succ = [], [], []
    for s in seeds:
        obs, _ = env.reset(seed=s)
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(policy(env, obs))
            done = term or trunc
            splits.append(info["split"])
            freqs.append(info["freq"])
            succ.append(info["success"])
    return np.array(splits), np.array(freqs), np.array(succ)


def describe(name, splits, freqs, succ):
    n_parts = (splits > 0).sum(1)
    print(f"{name}")
    print(f"  mean split [local, s1..sM]: {np.round(splits.mean(0), 3)}")
    print(f"  tasks split into 1/2/3/4+ pieces: "
          f"{[round(float((n_parts == k).mean()), 3) for k in (1, 2, 3)]} "
          f"{round(float((n_parts >= 4).mean()), 3)}")
    has_local = splits[:, 0] > 0
    f_local = freqs[has_local].mean() if has_local.any() else float("nan")
    print(f"  local share used in {has_local.mean():.3f} of tasks, "
          f"mean local freq when used: {f_local:.3f}")
    print(f"  success rate: {succ.mean():.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--config", default="configs/stable.yaml")
    p.add_argument("--episodes", type=int, default=5)
    args = p.parse_args()

    env = make_env(load_config(args.config))
    agent_cfg = load_config("configs/td3.yaml")
    agent_cfg["head"] = "normalize" if "normalize" in args.run else "softmax"
    agent = TD3(env.observation_space.shape[0], env.action_space.shape[0], agent_cfg)
    agent.load(os.path.join(args.run, "actor.pt"))

    seeds = eval_seeds(0, args.episodes)
    describe("TD3 " + os.path.basename(args.run), *rollout(env, agent.policy, seeds))
    describe("Greedy", *rollout(env, Greedy(), seeds))


if __name__ == "__main__":
    main()
