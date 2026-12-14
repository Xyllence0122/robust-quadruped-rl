"""Plot fall rate and velocity error against observation latency from evaluate_checkpoints.py output.

Usage: python scripts/plot_latency.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
COLORS = {512: "#84b9f3", 2048: "#257de0", 4096: "#0e3d7e"}
MARKERS = {512: "s", 2048: "^", 4096: "o"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def main():
    df = pd.concat(pd.read_csv(f) for f in sorted((REPO / "results/raw/latency").glob("eval_*.csv")))
    df["num_envs"] = df["run"].str.extract(r"rudin_(\d+)x")[0].astype(int)
    df["fall_pct"] = df["fall_rate"] * 100
    mean = df.groupby(["num_envs", "delay_ms"])[["fall_pct", "vel_error_xy", "episode_length"]].mean().reset_index()
    mean.to_csv(REPO / "results/processed/latency.csv", index=False)

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    panels = [(axes[0], "fall_pct", "Fall rate", "% of episodes"), (axes[1], "vel_error_xy", "Velocity error", "m/s")]
    for ax, column, title, ylabel in panels:
        for n, group in mean.groupby("num_envs"):
            ax.plot(group["delay_ms"], group[column], color=COLORS[n], marker=MARKERS[n], ms=8, lw=2,
                    markeredgecolor="white", label=f"Policy trained with {n} robots")
        ax.set_title(title, loc="left")
        ax.set(xlabel="Observation latency (ms)", ylabel=ylabel, xticks=sorted(mean["delay_ms"].unique()))
        ax.set_ylim(0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("Policies trained without latency collapse at 40 ms", x=0.01, ha="left", fontsize=14,
                 fontweight="bold")
    episodes = df.groupby("num_envs")["episodes"].sum() // df["delay_ms"].nunique()
    fig.text(0.01, 0.01, "Unitree Go2, flat terrain, sensors delayed at evaluation only. Episodes per point: "
             + ", ".join(f"{v:,} ({n} robots)" for n, v in episodes.items()) + ".", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    fig.savefig(REPO / "results/figures/latency.png", dpi=150)
    print(mean.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
