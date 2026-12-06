"""Re-run the final evaluation of every trained agent with the current metrics.

Example:
    python scripts/eval_agents.py

Loads results/train/<scenario>_<head>_seed<seed>/actor.pt and rewrites
final_eval.csv in the same folder, using the same episodes as the baselines.
"""
import glob
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agents.td3 import TD3  # noqa: E402
from offload_sim import load_config, make_env  # noqa: E402
from offload_sim.evaluate import eval_seeds, run_episodes  # noqa: E402


def main():
    torch.set_num_threads(1)
    agent_cfg = load_config("configs/td3.yaml")
    for path in sorted(glob.glob("results/train/*/actor.pt")):
        run_dir = os.path.dirname(path)
        base, seed = os.path.basename(run_dir).rsplit("_seed", 1)
        seed = int(seed)
        scenario, head = base.rsplit("_", 1)
        env_cfg = load_config(f"configs/{scenario}.yaml")
        env = make_env(env_cfg)
        cfg = dict(agent_cfg, head=head)
        agent = TD3(env.observation_space.shape[0], env.action_space.shape[0], cfg)
        agent.load(path)
        m = run_episodes(env, agent.policy, eval_seeds(seed, 10))
        row = {"scenario": scenario, "policy": f"td3_{head}", "seed": seed, **m}
        pd.DataFrame([row]).to_csv(os.path.join(run_dir, "final_eval.csv"), index=False)
        print(f"{run_dir}: success={m['success_rate']:.3f} p95={m['p95_delay']:.3f}s", flush=True)


if __name__ == "__main__":
    main()
