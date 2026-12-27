"""Train a TD3 agent on one scenario.

Example:
    python scripts/train.py --config configs/stable.yaml --seed 0 --steps 100000

Writes into results/train/<scenario>_<head>_seed<seed>/:
    episodes.csv    one row per training episode
    eval.csv        periodic evaluation with the deterministic policy
    final_eval.csv  final evaluation on the same episodes the baselines use
    actor.pt        trained weights
"""
import argparse
import copy
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agents.td3 import TD3, ReplayBuffer  # noqa: E402
from offload_sim import load_config, make_env  # noqa: E402
from offload_sim.evaluate import eval_seeds, run_episodes  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/stable.yaml")
    p.add_argument("--agent-config", default="configs/td3.yaml")
    p.add_argument("--head", default=None, help="override the head in the agent config")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--final-episodes", type=int, default=10)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", default="results/train")
    p.add_argument("--delay-cap", type=float, default=None,
                   help="train with another cap on the delay penalty; evaluation "
                        "always uses the scenario's own reward settings")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    env_cfg = load_config(args.config)
    agent_cfg = load_config(args.agent_config)
    if args.head:
        agent_cfg["head"] = args.head
    run_dir = os.path.join(args.out, f"{env_cfg['name']}_{agent_cfg['head']}_seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)

    train_cfg = copy.deepcopy(env_cfg)
    if args.delay_cap is not None:
        train_cfg["reward"]["delay_cap"] = args.delay_cap
    env = make_env(train_cfg)
    eval_env = make_env(env_cfg)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    agent = TD3(obs_dim, act_dim, agent_cfg)
    buf = ReplayBuffer(obs_dim, act_dim, agent_cfg["buffer_size"])
    rng = np.random.default_rng(args.seed)

    # training episodes get their own seeds, far from the evaluation seeds
    ep_seed = 10_000_000 + args.seed * 100_000
    obs, _ = env.reset(seed=ep_seed)
    ep_ret, ep_succ, ep_delay, ep_energy, ep_len, n_ep = 0.0, 0, 0.0, 0.0, 0, 0
    episodes, evals = [], []
    t0 = time.time()

    for step in range(1, args.steps + 1):
        if step <= agent_cfg["warmup_steps"]:
            split = rng.dirichlet(np.ones(act_dim - 1))
            action = np.concatenate([split, [rng.uniform()]])
        else:
            action = agent.act(obs, explore=True)

        obs2, r, term, trunc, info = env.step(action)
        # time-limit truncation is not a real terminal state, so done stays 0
        buf.add(obs, action, r, obs2, float(term))
        obs = obs2
        ep_ret += r
        ep_succ += info["success"]
        ep_delay += info["delay"]
        ep_energy += info["energy"]
        ep_len += 1

        if step > agent_cfg["warmup_steps"]:
            agent.update(buf, agent_cfg["batch_size"])

        if term or trunc:
            episodes.append({
                "episode": n_ep, "step": step, "return": ep_ret,
                "success_rate": ep_succ / ep_len, "avg_delay": ep_delay / ep_len,
                "avg_energy": ep_energy / ep_len,
            })
            n_ep += 1
            obs, _ = env.reset(seed=ep_seed + n_ep)
            ep_ret, ep_succ, ep_delay, ep_energy, ep_len = 0.0, 0, 0.0, 0.0, 0

        if step % agent_cfg["eval_every"] == 0:
            # held-out seeds that neither training nor the final test uses
            seeds = [5_000_000 + i for i in range(agent_cfg["eval_episodes"])]
            m = run_episodes(eval_env, agent.policy, seeds)
            evals.append({"step": step, **m})
            print(f"[{run_dir}] step {step:>7d}  eval success={m['success_rate']:.3f} "
                  f"delay={m['avg_delay']:.3f}s energy={m['avg_energy']:.3f}J "
                  f"return={m['return']:.1f}  ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(episodes).to_csv(os.path.join(run_dir, "episodes.csv"), index=False)
            pd.DataFrame(evals).to_csv(os.path.join(run_dir, "eval.csv"), index=False)

    agent.save(os.path.join(run_dir, "actor.pt"))
    pd.DataFrame(episodes).to_csv(os.path.join(run_dir, "episodes.csv"), index=False)
    pd.DataFrame(evals).to_csv(os.path.join(run_dir, "eval.csv"), index=False)

    final = run_episodes(eval_env, agent.policy, eval_seeds(args.seed, args.final_episodes))
    policy_name = f"td3_{agent_cfg['head']}"
    if args.delay_cap is not None:
        policy_name += f"_cap{args.delay_cap:g}"
    final = {"scenario": env_cfg["name"], "policy": policy_name,
             "seed": args.seed, **final}
    pd.DataFrame([final]).to_csv(os.path.join(run_dir, "final_eval.csv"), index=False)
    print(f"[{run_dir}] final: {final}  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
