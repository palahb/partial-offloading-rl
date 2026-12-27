"""Build the result tables and figures from the saved CSV files.

Example:
    python scripts/make_plots.py

Reads results/baselines/per_seed.csv and results/train/*/{eval,final_eval}.csv,
writes results/summary.csv, results/summary.md and PNG figures in results/figures/.
"""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RES = "results"
FIG = os.path.join(RES, "figures")
SCENARIOS = ["stable", "fluctuating", "more_devices", "server_failure"]
POLICIES = ["local_only", "best_server", "random", "greedy", "greedy_plus", "greedy_plus_giveup",
            "td3_softmax", "td3_normalize", "td3_dirichlet"]
LABELS = {
    "local_only": "Local only", "best_server": "Best server", "random": "Random split",
    "greedy": "Greedy", "greedy_plus": "Greedy+", "greedy_plus_giveup": "Greedy+ give-up",
    "td3_softmax": "TD3 + softmax",
    "td3_normalize": "TD3 + normalise", "td3_dirichlet": "TD3 + Dirichlet",
}
# fixed colour per policy so it never changes between figures
COLORS = {
    "local_only": "#2a78d6", "best_server": "#eb6834", "random": "#1baf7a",
    "greedy": "#eda100", "greedy_plus": "#8a5a00", "greedy_plus_giveup": "#52514e",
    "td3_softmax": "#e87ba4",
    "td3_normalize": "#008300", "td3_dirichlet": "#6c4ed9",
}
METRICS = [
    ("success_rate", "Deadline success rate", False),
    ("avg_delay", "Average delay per task (s, log scale)", True),
    ("p95_delay", "95th percentile delay (s, log scale)", True),
    ("avg_energy", "Average device energy per task (J)", False),
]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10,
})


def load_all():
    frames = [pd.read_csv(os.path.join(RES, "baselines", "per_seed.csv"))]
    for f in glob.glob(os.path.join(RES, "train", "*", "final_eval.csv")):
        frames.append(pd.read_csv(f))
    return pd.concat(frames, ignore_index=True)


def summarise(df):
    cols = ["success_rate", "avg_delay", "p95_delay", "avg_energy", "return"]
    g = df.groupby(["scenario", "policy"])
    s = g[cols].agg(["mean", "std"])
    s.columns = [f"{m}_{k}" for m, k in s.columns]
    s["n_seeds"] = g.size()
    s = s.reset_index()
    order = {p: i for i, p in enumerate(POLICIES)}
    s["_o"] = s["policy"].map(order)
    s["_s"] = s["scenario"].map({k: i for i, k in enumerate(SCENARIOS)})
    return s.sort_values(["_s", "_o"]).drop(columns=["_o", "_s"])


def write_markdown(s, path):
    lines = []
    for scen in SCENARIOS:
        sub = s[s.scenario == scen]
        if sub.empty:
            continue
        lines += [f"### {scen}", "",
                  "| Policy | Success rate | Avg delay (s) | p95 delay (s) | Avg energy (J) "
                  "| Return | Seeds |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in sub.iterrows():
            lines.append(
                f"| {LABELS.get(r.policy, r.policy)} "
                f"| {r.success_rate_mean:.3f} ± {r.success_rate_std:.3f} "
                f"| {r.avg_delay_mean:.3f} ± {r.avg_delay_std:.3f} "
                f"| {r.p95_delay_mean:.3f} ± {r.p95_delay_std:.3f} "
                f"| {r.avg_energy_mean:.3f} ± {r.avg_energy_std:.3f} "
                f"| {r.return_mean:.1f} ± {r.return_std:.1f} | {int(r.n_seeds)} |")
        lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def bar_figure(s, metric, ylabel, log, path):
    present = [p for p in POLICIES if p in set(s.policy)]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    n = len(present)
    width = 0.8 / n
    x = np.arange(len(SCENARIOS))
    for i, pol in enumerate(present):
        means, stds, xs = [], [], []
        for k, scen in enumerate(SCENARIOS):
            row = s[(s.scenario == scen) & (s.policy == pol)]
            if row.empty:
                continue
            xs.append(x[k] - 0.4 + width * (i + 0.5))
            means.append(row[f"{metric}_mean"].iloc[0])
            stds.append(row[f"{metric}_std"].fillna(0).iloc[0])
        ax.bar(xs, means, width, yerr=stds, color=COLORS[pol], label=LABELS[pol],
               edgecolor=SURFACE, linewidth=1.5,
               error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 2})
        if metric == "success_rate":
            for xx, m, sd in zip(xs, means, stds):
                ax.text(xx, m + sd + 0.02, f"{m:.2f}", ha="center", va="bottom",
                        fontsize=7, color=MUTED, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([sc.replace("_", " ") for sc in SCENARIOS])
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    if log:
        ax.set_yscale("log")
    if metric == "success_rate":
        ax.set_ylim(0, 1.15)
    ax.legend(ncol=min(n, 4), loc="upper center", bbox_to_anchor=(0.5, 1.25),
              frameon=False, fontsize=8.5, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def training_curves(s):
    """One figure per scenario and metric: TD3 curves plus baseline levels."""
    groups = {}
    for f in glob.glob(os.path.join(RES, "train", "*", "eval.csv")):
        name = os.path.basename(os.path.dirname(f))
        scen_head = name.rsplit("_seed", 1)[0]
        scen, head = scen_head.rsplit("_", 1)
        groups.setdefault(scen, {}).setdefault(head, []).append(pd.read_csv(f))

    for scen, heads in groups.items():
        for metric, ylabel in [("success_rate", "Deadline success rate (eval)"),
                               ("return", "Episode return (eval)"),
                               ("avg_energy", "Average device energy per task (J, eval)")]:
            fig, ax = plt.subplots(figsize=(7, 3.8))
            for head, dfs in sorted(heads.items()):
                pol = f"td3_{head}"
                n = min(len(d) for d in dfs)
                steps = dfs[0]["step"].values[:n]
                vals = np.stack([d[metric].values[:n] for d in dfs])
                m, sd = vals.mean(0), vals.std(0, ddof=1)
                ax.plot(steps, m, color=COLORS[pol], lw=2,
                        label=f"{LABELS[pol]} (mean ± std, {len(dfs)} seeds)")
                ax.fill_between(steps, m - sd, m + sd, color=COLORS[pol], alpha=0.18, lw=0)
            # baseline levels on the same scenario, as dashed reference lines
            levels = []
            for pol in ["greedy_plus_giveup", "greedy_plus", "greedy", "random", "local_only"]:
                row = s[(s.scenario == scen) & (s.policy == pol)]
                if not row.empty:
                    y = row[f"{metric}_mean"].iloc[0]
                    ax.axhline(y, color=COLORS[pol], ls="--", lw=1.2)
                    levels.append((y, LABELS[pol]))
            # nudge the right-hand labels apart when two lines sit close together
            lo, hi = ax.get_ylim()
            gap = 0.05 * (hi - lo)
            placed = []
            for y, text in sorted(levels):
                ty = max(y, placed[-1] + gap) if placed else y
                placed.append(ty)
                ax.text(ax.get_xlim()[1], ty, f" {text}", va="center",
                        fontsize=8, color=MUTED, clip_on=False)
            ax.set_xlabel("Training steps")
            ax.set_ylabel(ylabel)
            ax.set_title(f"TD3 training on the {scen.replace('_', ' ')} scenario",
                         fontsize=10, loc="left")
            ax.legend(frameon=False, fontsize=8, loc="center right")
            fig.tight_layout()
            fig.savefig(os.path.join(FIG, f"training_{scen}_{metric}.png"), dpi=200)
            plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    s = summarise(load_all())
    s.to_csv(os.path.join(RES, "summary.csv"), index=False, float_format="%.4f")
    write_markdown(s, os.path.join(RES, "summary.md"))
    for metric, ylabel, log in METRICS:
        bar_figure(s, metric, ylabel, log, os.path.join(FIG, f"compare_{metric}.png"))
    training_curves(s)
    print(f"wrote {RES}/summary.csv, {RES}/summary.md and figures in {FIG}/")


if __name__ == "__main__":
    main()
