"""Compare Method A (trained without latency) and Method B (trained with random 0-80 ms latency).

Reads results/raw/latency_training/eval.csv (written by evaluate_checkpoints.py), writes the
per-condition mean and standard deviation across training seeds to results/processed/, and draws
results/figures/latency_training.png.

Usage: python scripts/plot_latency_training.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
STEP_S = 0.02  # control period of the Go2 task (50 Hz), checked in the runtime log
TRAIN_MAX_MS = 80  # Method B samples 0-4 control steps (configs/randomized_latency.yaml)
METHODS = {  # categorical slots 1 and 2 of the reference palette; marker shape is the secondary encoding
    "baseline": ("A: trained without latency", "#257de0", "o"),
    "randomized_latency": ("B: trained with 0-80 ms latency", "#f47230", "s"),
}
INK, MUTED, GRID, BAND = "#191919", "#666666", "#e7e7e7", "#f4f4f4"
METRICS = [
    ("fall_pct", "Fall rate", "% of episodes"),
    ("vel_error_xy", "Velocity tracking error", "m/s"),
    ("episode_s", "Episode length", "seconds (max 20)"),
]


def load() -> pd.DataFrame:
    df = pd.read_csv(REPO / "results/raw/latency_training/eval.csv")
    df["method"] = df["run"].str.replace(r"_s\d+$", "", regex=True)
    df["train_seed"] = df["run"].str.extract(r"_s(\d+)$")[0].astype(int)
    df["fall_pct"] = df["fall_rate"] * 100
    df["episode_s"] = df["episode_length"] * STEP_S
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    stats = df.groupby(["method", "delay_ms"])[[m for m, _, _ in METRICS]].agg(["mean", "std", "count"])
    stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
    return stats.reset_index()


def plot(df: pd.DataFrame, stats: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    delays = sorted(df["delay_ms"].unique())
    x_of = {d: i for i, d in enumerate(delays)}  # even spacing so 0-40 ms stays readable
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, (metric, title, ylabel) in zip(axes, METRICS):
        trained = [i for d, i in x_of.items() if d <= TRAIN_MAX_MS]
        ax.axvspan(min(trained) - 0.4, max(trained) + 0.4, color=BAND, zorder=0)
        for method, (label, color, marker) in METHODS.items():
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
    # direct labels at line ends on the first panel; legend stays for the other two
    for method, (label, color, _) in METHODS.items():
        end = stats[(stats["method"] == method) & (stats["delay_ms"] == delays[-1])]["fall_pct_mean"].item()
        axes[0].annotate(label.split(":")[0], (x_of[delays[-1]], end), xytext=(8, 0), textcoords="offset points",
                         va="center", color=INK, fontsize=10, fontweight="bold")
    axes[0].set_xlim(-0.5, len(delays) - 0.2)
    axes[1].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Training with random latency trades clean tracking accuracy for robustness to delay",
                 x=0.01, ha="left", fontsize=14, fontweight="bold")
    seeds = [int(s) for s in sorted(df["train_seed"].unique())]
    episodes = int(df["episodes"].iloc[0])
    fig.text(0.01, 0.01, f"Unitree Go2, flat terrain, 300 PPO iterations, 4,096 robots. Lines: mean of {len(seeds)} "
             f"training seeds {seeds}; band: ±1 std; dots: individual seeds.\n{episodes:,} evaluation episodes "
             "per seed and latency. Latency is applied to sensor readings only (not the velocity command or the "
             "previous action).", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(REPO / "results/figures/latency_training.png", dpi=150)


def main():
    df = load()
    stats = summarize(df)
    out = REPO / "results/processed/latency_training.csv"
    stats.to_csv(out, index=False)
    plot(df, stats)
    cols = ["method", "delay_ms"] + [f"{m}_{s}" for m, _, _ in METRICS for s in ("mean", "std")]
    print(stats[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
