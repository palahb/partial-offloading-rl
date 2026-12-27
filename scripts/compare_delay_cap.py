"""Look at very late tasks: how many there are, which node held them up, and
whether a higher cap on the delay penalty in training reduces them.

Example:
    python scripts/compare_delay_cap.py

Tests every agent in results/train (cap 2, the default) and in
results/train_cap10 (cap 10) on the same episodes with the default environment
settings. A task is "past the cap" when its delay is at least twice its deadline,
so the default reward no longer punishes extra delay. Each such task is counted
under the node that caused it: the device, a working server, or a failed server.
The uses_* columns give the share of tasks that send work to each node.

Writes one row per agent to results/delay_cap/per_seed.csv, means and stds to
results/delay_cap/summary.csv, and results/figures/delay_cap.png, where the rules
come from results/summary.csv.
"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agents.td3 import TD3  # noqa: E402
from offload_sim import load_config, make_env  # noqa: E402
from offload_sim.evaluate import eval_seeds  # noqa: E402

SCENARIOS = ["stable", "fluctuating", "more_devices", "server_failure"]
FOLDERS = {2: "results/train", 10: "results/train_cap10"}
OUT = "results/delay_cap"


def test_agent(job):
    cap, scenario, head, seed, path = job
    torch.set_num_threads(1)
    env = make_env(load_config(f"configs/{scenario}.yaml"))
    cfg = dict(load_config("configs/td3.yaml"), head=head)
    agent = TD3(env.observation_space.shape[0], env.action_space.shape[0], cfg)
    agent.load(path)
    rows, p95, used = [], [], []
    for s in eval_seeds(seed, 10):
        obs, _ = env.reset(seed=s)
        done, delays = False, []
        while not done:
            up, deadline = env.available.copy(), env.task[2]
            action = agent.policy(env, obs)
            split, freq = env.parse_action(action)
            res = env.evaluate(split, freq)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
            late = info["delay"] >= 2.0 * deadline
            lost = bool((split[1:][~up] > 0).any())
            on_device = not lost and res["local_finish"] >= res["server_finish"].max()
            rows.append((info["success"], info["energy"], late, late and on_device,
                         late and not lost and not on_device, late and lost,
                         info["delay"] > 10.0))
            delays.append(info["delay"])
            used.append(split > 0)
        p95.append(np.percentile(delays, 95))
    m = np.array(rows, dtype=float).mean(0)
    u = np.mean(used, axis=0)  # share of tasks that send work to each node
    return {"scenario": scenario, "head": head, "cap": cap, "seed": seed,
            "success_rate": m[0], "p95_delay": np.mean(p95), "avg_energy": m[1],
            "past_cap": m[2], "past_cap_device": m[3], "past_cap_server": m[4],
            "past_cap_failed": m[5], "over_10s": m[6],
            "uses_device": u[0], "uses_server1": u[1], "uses_server2": u[2], "uses_server3": u[3]}


def main():
    jobs = []
    for cap, folder in FOLDERS.items():
        for path in sorted(glob.glob(f"{folder}/*/actor.pt")):
            base, seed = os.path.basename(os.path.dirname(path)).rsplit("_seed", 1)
            scenario, head = base.rsplit("_", 1)
            jobs.append((cap, scenario, head, int(seed), path))
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 5))) as pool:
        df = pd.DataFrame(pool.map(test_agent, jobs))
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(f"{OUT}/per_seed.csv", index=False, float_format="%.4f")
    g = df.groupby(["scenario", "head", "cap"], sort=False)[list(df.columns[4:])]
    s = g.agg(["mean", "std"])
    s.columns = ["_".join(c) for c in s.columns]
    s["n_seeds"] = g.size()
    s.to_csv(f"{OUT}/summary.csv", float_format="%.4f")
    print(s.filter(like="mean").round(3).to_string())
    if (df["cap"] == 10).sum() == 12:
        figure(s)


def figure(s):
    s = s.xs("softmax", level="head").reset_index()
    s["policy"] = "TD3, cap " + s["cap"].astype(str)
    s = s.set_index(["scenario", "policy"])
    # the rules do not depend on the cap, so take them from the main results
    base = pd.read_csv("results/summary.csv")
    base["policy"] = base["policy"].replace({"greedy_plus": "Greedy+",
                                             "greedy_plus_giveup": "Greedy+ give-up"})
    s = pd.concat([s, base.set_index(["scenario", "policy"])])

    labels = ["Greedy+", "Greedy+ give-up", "TD3, cap 2", "TD3, cap 10"]
    colours = ["#8a5a00", "#8a8984", "#e87ba4", "#2a78d6"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, metric, ylabel in [(axes[0], "success_rate", "Deadlines met"),
                               (axes[1], "p95_delay", "95th percentile delay (s, log scale)")]:
        for i, (label, colour) in enumerate(zip(labels, colours)):
            sub = s.xs(label, level="policy").reindex(SCENARIOS)
            x = np.arange(4) + 0.2 * (i - 1.5)
            ax.bar(x, sub[f"{metric}_mean"], 0.19, yerr=sub[f"{metric}_std"], color=colour,
                   label=label, error_kw={"elinewidth": 1, "capsize": 2, "ecolor": "#52514e"})
        ax.set_xticks(range(4), [c.replace("_", " ") for c in SCENARIOS], fontsize=9)
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e4e3df")
        ax.set_axisbelow(True)
    axes[1].set_yscale("log")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig("results/figures/delay_cap.png", dpi=200)


if __name__ == "__main__":
    main()
