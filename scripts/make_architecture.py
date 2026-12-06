"""Draw the system and software architecture figure used in the report.

Example:
    python scripts/make_architecture.py
Writes results/figures/architecture.png.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, MUTED, LINE, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"


def box(ax, x, y, w, h, title, lines=(), color=BLUE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                fc=SURFACE, ec=color, lw=1.6))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.006), w, 0.006, boxstyle="square,pad=0",
                                fc=color, ec=color, lw=0))
    ax.text(x + 0.012, y + h - 0.028, title, fontsize=10, fontweight="bold",
            color=INK, va="top")
    for i, t in enumerate(lines):
        ax.text(x + 0.012, y + h - 0.085 - i * 0.062, t, fontsize=9, color=MUTED, va="top")


def arrow(ax, p, q, text=None, offset=(0, 0.015), rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, color=LINE,
                                 lw=1.2, connectionstyle=f"arc3,rad={rad}"))
    if text:
        mx, my = (p[0] + q[0]) / 2 + offset[0], (p[1] + q[1]) / 2 + offset[1]
        ax.text(mx, my, text, fontsize=8.5, color=MUTED, ha="center", va="bottom")


def main():
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.patch.set_facecolor(SURFACE)
    ax.set_xlim(-0.015, 1.005)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # inputs
    box(ax, 0.005, 0.60, 0.20, 0.32, "Configuration (YAML)",
        ["default.yaml", "4 scenario files", "td3.yaml (agent)"], YELLOW)
    box(ax, 0.005, 0.12, 0.20, 0.38, "Experiment scripts",
        ["run_baselines.py", "train.py", "fixed episode seeds", "3 seeds per setting"], YELLOW)

    # environment
    box(ax, 0.26, 0.12, 0.345, 0.80, "Simulated MEC network (OffloadEnv)",
        ["Task generator: device n, (D, C, deadline)",
         "Channel: Shannon rate, path loss,",
         "    Rayleigh fading per slot",
         "Queues: device and server backlog,",
         "    background load, drain per slot",
         "Delay and energy model per piece",
         "Scenario logic: fluctuation, failure",
         "Reward: success, energy, delay",
         "Checked by 14 unit tests"], BLUE)

    # decision makers
    box(ax, 0.665, 0.56, 0.325, 0.36, "TD3 agent",
        ["Actor MLP, raw outputs z",
         "Head: softmax split + sigmoid freq",
         "    (also: normalise, Dirichlet)",
         "Twin critics, replay buffer"], ORANGE)
    box(ax, 0.665, 0.12, 0.325, 0.34, "Baselines",
        ["Local only, best server, random",
         "Greedy (7 fixed splits)",
         "Greedy+ and Greedy+ give-up",
         "    (use the env delay model)"], AQUA)

    # interaction loop
    arrow(ax, (0.605, 0.80), (0.665, 0.80), "state,\nreward", offset=(0, 0.01))
    arrow(ax, (0.665, 0.68), (0.605, 0.68), "action", offset=(0, 0.01))
    arrow(ax, (0.605, 0.36), (0.665, 0.36), "state", offset=(0, 0.01))
    arrow(ax, (0.665, 0.24), (0.605, 0.24), "action", offset=(0, 0.01))

    # config and scripts into env
    arrow(ax, (0.205, 0.76), (0.26, 0.76), "params", offset=(0, 0.012))
    arrow(ax, (0.205, 0.30), (0.26, 0.30), "run", offset=(0, 0.012))

    # outputs
    ax.text(0.4325, 0.045, "Outputs: per-episode metrics (success, delay, energy) as CSV,"
            " then make_plots.py builds tables and figures",
            fontsize=9, color=MUTED, ha="center")
    arrow(ax, (0.4325, 0.12), (0.4325, 0.075))

    fig.tight_layout()
    out = os.path.join("results", "figures", "architecture.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=220, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
