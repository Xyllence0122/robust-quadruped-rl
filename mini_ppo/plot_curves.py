"""Learning curves for mini PPO runs, mean and std across seeds.

Runs are grouped by name with the trailing _s<seed> removed. Usage:
    uv run python -m mini_ppo.plot_curves default no_vclip rewnorm --out results/figures/mini_ppo_pendulum.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COLORS = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3 of the reference palette
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
LABELS = {
    "default": "raw reward + value clipping",
    "no_vclip": "raw reward, no value clipping",
    "rewnorm": "reward normalization + value clipping",
}


def load(runs_dir: Path, group: str) -> pd.DataFrame:
    frames = []
    for csv in sorted(runs_dir.glob(f"{group}_s*/progress.csv")):
        df = pd.read_csv(csv)
        df["seed"] = csv.parent.name.rsplit("_s", 1)[1]
        # episodes end every 200 steps, so a few iterations log no episode: carry the last value
        df["episode_return"] = df["episode_return"].ffill()
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no runs named {group}_s* in {runs_dir}")
    return pd.concat(frames)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    summary = []
    for color, group in zip(COLORS, args.groups):
        df = load(args.runs_dir, group)
        label = LABELS.get(group, group)
        for ax, metric in zip(axes, ["episode_return", "explained_variance"]):
            wide = df.pivot(index="global_step", columns="seed", values=metric)
            mean, std = wide.mean(axis=1), wide.std(axis=1)
            ax.fill_between(wide.index, mean - std, mean + std, color=color, alpha=0.15, lw=0)
            ax.plot(wide.index, mean, color=color, lw=2, label=label)
            ax.annotate(label, (wide.index[-1], mean.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
        last = df[df["global_step"] >= df["global_step"].max() * 0.9].groupby("seed")["episode_return"].mean()
        summary.append((label, df["seed"].nunique(), last.mean(), last.std(), last.round(0).tolist()))

    for ax, title, ylabel in [(axes[0], "Episode return (higher is better)", "return"),
                              (axes[1], "Critic quality", "explained variance")]:
        ax.set_title(title, loc="left")
        ax.set(xlabel="environment steps", ylabel=ylabel)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0)
        right = max(line.get_xdata()[-1] for line in ax.get_lines())
        ax.set_xticks([t for t in ax.get_xticks() if 0 <= t <= right])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
        ax.set_xlim(0, right * 1.45)  # room for direct labels
    axes[1].set_ylim(-0.1, 1.05)
    n = summary[0][1]
    fig.suptitle("mini PPO on Pendulum-v1: the critic only learns once rewards are rescaled", x=0.01, ha="left",
                 fontsize=14, fontweight="bold")
    fig.text(0.01, 0.01, f"Lines: mean of {n} seeds, band: ±1 std. Return is the raw environment return of finished "
             "episodes (200 steps each).", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)

    print("final 10% of training, mean episode return per seed:")
    for label, seeds, mean, std, per_seed in summary:
        print(f"  {label:42s} {mean:8.1f} ± {std:6.1f}  (n={seeds}) seeds: {per_seed}")


if __name__ == "__main__":
    main()
