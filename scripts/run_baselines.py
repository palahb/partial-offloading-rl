"""Evaluate the four baselines on every scenario and save the results.

Example:
    python scripts/run_baselines.py --seeds 0 1 2 --episodes 10
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from offload_sim import load_config, make_env  # noqa: E402
from offload_sim.baselines import all_baselines  # noqa: E402
from offload_sim.evaluate import eval_seeds, run_episodes  # noqa: E402

SCENARIOS = ["stable", "fluctuating", "more_devices", "server_failure"]
METRICS = ["success_rate", "avg_delay", "p95_delay", "avg_energy", "return"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--episodes", type=int, default=10, help="episodes per seed")
    p.add_argument("--out", default="results/baselines")
    p.add_argument("--policies", nargs="+", default=None,
                   help="run only these policies and update their rows in per_seed.csv")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for scen in args.scenarios:
        env = make_env(load_config(f"configs/{scen}.yaml"))
        for seed in args.seeds:
            for pol in all_baselines(seed):
                if args.policies and pol.name not in args.policies:
                    continue
                m = run_episodes(env, pol, eval_seeds(seed, args.episodes))
                rows.append({"scenario": scen, "policy": pol.name, "seed": seed, **m})
                print(f"{scen:15s} seed={seed} {pol.name:12s} "
                      f"success={m['success_rate']:.3f} delay={m['avg_delay']:.3f}s "
                      f"energy={m['avg_energy']:.3f}J")

    per_seed = pd.DataFrame(rows)
    old = os.path.join(args.out, "per_seed.csv")
    if args.policies and os.path.exists(old):
        prev = pd.read_csv(old)
        prev = prev[~prev.policy.isin(args.policies)]
        per_seed = pd.concat([prev, per_seed], ignore_index=True)
    per_seed.to_csv(os.path.join(args.out, "per_seed.csv"), index=False)

    # mean and std over seeds (each seed is already an average over episodes)
    summary = per_seed.groupby(["scenario", "policy"])[METRICS].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False, float_format="%.4f")
    print(f"\nsaved {args.out}/per_seed.csv and {args.out}/summary.csv")


if __name__ == "__main__":
    main()
