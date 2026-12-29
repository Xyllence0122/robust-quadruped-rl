"""Compare Method A (trained without latency) and Method B (trained with random 0-80 ms latency).

Reads results/raw/latency_training/eval.csv (written by evaluate_checkpoints.py), writes the
per-condition mean and standard deviation across training seeds to results/processed/, and draws
results/figures/latency_training.png. Method C1 (history_actions) is drawn when the CSV contains it.

Usage: python scripts/plot_latency_training.py
       python scripts/plot_latency_training.py --csv results/raw/latency_1500/eval.csv --name latency_1500 \
           --iterations 1500 --title "..."
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
STEP_S = 0.02  # control period of the Go2 task (50 Hz), checked in the runtime log
TRAIN_MAX_MS = 80  # Method B samples 0-4 control steps (configs/randomized_latency.yaml)
METHODS = {  # categorical slots 1-3 of the reference palette; marker shape is the secondary encoding
    "baseline": ("A: trained without latency", "#257de0", "o"),
    "randomized_latency": ("B: trained with 0-80 ms latency", "#f47230", "s"),
    "history_actions": ("C1: B + last 8 actions", "#00b894", "^"),
}
INK, MUTED, GRID, BAND = "#191919", "#666666", "#e7e7e7", "#f4f4f4"
METRICS = [
    ("fall_pct", "Fall rate", "% of episodes"),
    ("vel_error_xy", "Velocity tracking error", "m/s"),
    ("episode_s", "Episode length", "seconds (max 20)"),
]


def load(csv: Path) -> pd.DataFrame:
    df = pd.read_csv(csv)
    df["method"] = df["run"].str.replace(r"_s\d+$", "", regex=True).str.removeprefix("rough_")
    df["train_seed"] = df["run"].str.extract(r"_s(\d+)$")[0].astype(int)
    df["fall_pct"] = df["fall_rate"] * 100
    df["episode_s"] = df["episode_length"] * STEP_S
    df["eval_episodes"] = df["episodes"] * df.groupby("run")["eval_seed"].transform("nunique")
    # one row per policy and latency: average the evaluation seeds first, so spread is across training seeds
    keys = ["method", "run", "train_seed", "delay_ms"]
    return df.groupby(keys)[[m for m, _, _ in METRICS] + ["eval_episodes"]].mean().reset_index()


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    stats = df.groupby(["method", "delay_ms"])[[m for m, _, _ in METRICS]].agg(["mean", "std", "count"])
    stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
    return stats.reset_index()


def plot(df: pd.DataFrame, stats: pd.DataFrame, args: argparse.Namespace) -> None:
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    delays = sorted(df["delay_ms"].unique())
    methods = set(df["method"])
    x_of = {d: i for i, d in enumerate(delays)}  # even spacing so 0-40 ms stays readable
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, (metric, title, ylabel) in zip(axes, METRICS):
        trained = [i for d, i in x_of.items() if d <= TRAIN_MAX_MS]
        ax.axvspan(min(trained) - 0.4, max(trained) + 0.4, color=BAND, zorder=0)
        for method, (label, color, marker) in METHODS.items():
            if method not in methods:
                continue
            s = stats[stats["method"] == method]
            x = s["delay_ms"].map(x_of)
            mean, std = s[f"{metric}_mean"], s[f"{metric}_std"]
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, lw=0)
            ax.plot(x, mean, color=color, marker=marker, ms=8, lw=2, markeredgecolor="white", label=label, zorder=3)
            seeds = df[df["method"] == method]
            ax.scatter(seeds["delay_ms"].map(x_of), seeds[metric], s=14, color=color, alpha=0.5, lw=0, zorder=2)
        ax.set_title(title, loc="left")
        ax.set(xlabel="Observation latency at evaluation (ms)", ylabel=ylabel)
        ax.set_xticks(list(x_of.values()), [str(d) for d in delays])
        ax.set_ylim(0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0)
    axes[0].text(min(trained) - 0.3, axes[0].get_ylim()[1] * 0.97, "shaded: B's training range", ha="left", va="top",
                 color=MUTED, fontsize=9)
    # direct labels at line ends on the first panel, pushed apart when two ends nearly meet; legend stays for the others
    ends = sorted((stats[(stats["method"] == m) & (stats["delay_ms"] == delays[-1])]["fall_pct_mean"].item(), m)
                  for m in METHODS if m in methods)
    gap, placed = axes[0].get_ylim()[1] * 0.07, []
    for end, method in reversed(ends):
        y = min(end, placed[-1] - gap) if placed else end
        placed.append(y)
        axes[0].annotate(METHODS[method][0].split(":")[0], (x_of[delays[-1]], end), xytext=(x_of[delays[-1]] + 0.15, y),
                         textcoords="data", va="center", color=INK, fontsize=10, fontweight="bold")
    axes[0].set_xlim(-0.5, len(delays) - 0.2)
    axes[1].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle(args.title,
                 x=0.01, ha="left", fontsize=14, fontweight="bold")
    seeds = [int(s) for s in sorted(df["train_seed"].unique())]
    episodes = int(df["eval_episodes"].iloc[0])
    lines = (f"Lines: training seed {seeds[0]}." if len(seeds) == 1 else
             f"Lines: mean of {len(seeds)} training seeds {seeds}; band: ±1 std; dots: individual seeds.")
    fig.text(0.01, 0.01, f"Unitree Go2, {args.terrain}, {args.iterations:,} PPO iterations, 4,096 robots. {lines}\n"
             f"{episodes:,} evaluation episodes "
             "per seed and latency. Latency is applied to sensor readings only (not the velocity command or the "
             "previous action).", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(REPO / f"results/figures/{args.name}.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, default=REPO / "results/raw/latency_training/eval.csv")
    parser.add_argument("--name", default="latency_training", help="file name of the summary and the figure")
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--terrain", default="flat terrain", help="terrain description for the footnote")
    parser.add_argument("--title", default="After 300 iterations, B falls less under delay but does not yet track "
                        "(under-trained)")
    args = parser.parse_args()
    df = load(args.csv)
    stats = summarize(df)
    out = REPO / f"results/processed/{args.name}.csv"
    stats.to_csv(out, index=False)
    plot(df, stats, args)
    cols = ["method", "delay_ms"] + [f"{m}_{s}" for m, _, _ in METRICS for s in ("mean", "std")]
    print(stats[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
