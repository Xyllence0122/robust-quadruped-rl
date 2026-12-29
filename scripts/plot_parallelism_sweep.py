"""Plot the parallelism sweep (scaled-down Rudin et al. 2021, Fig. 4) from raw logs.

Run inside the Isaac Lab environment, which provides TensorBoard and Matplotlib:
    cd ~/IsaacLab && uv run --no-sync python <repo>/scripts/plot_parallelism_sweep.py
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "results/raw/parallelism_sweep"
COLORS = {512: "#84b9f3", 2048: "#519ced", 4096: "#257de0", 8192: "#1757ac", 16384: "#0e3d7e"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def load(log_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, list]]:
    """Per-run results, their mean and standard deviation over training seeds, and the seed-averaged curves."""
    evals = pd.concat(pd.read_csv(f) for f in sorted(RAW.glob("eval*.csv"))).drop_duplicates("run")
    rows, runs = [], {}
    for _, row in evals.iterrows():
        name = re.search(r"rudin_(\d+)x(\d+)_s(\d+)$", row["run"])
        n, steps, seed = int(name[1]), int(name[2]), int(name[3])
        train_s = float(re.search(r"Training time: ([\d.]+)", (RAW / f"{name[0]}.log").read_text())[1])
        rows.append({**row, "num_envs": n, "num_steps": steps, "seed": seed, "train_min": train_s / 60})
        events = EventAccumulator(str(next((log_root / row["run"]).glob("events*"))))
        events.Reload()
        runs.setdefault(n, []).append(pd.Series({s.step: s.value for s in events.Scalars("Train/mean_reward")}))
    per_run = pd.DataFrame(rows).sort_values(["num_envs", "seed"])
    per_run["fall_pct"] = per_run["fall_rate"] * 100
    stats = per_run.groupby(["num_envs", "num_steps"])[["vel_error_xy", "fall_pct", "train_min", "return_mean"]]
    summary = stats.mean().join(stats.std(), rsuffix="_std").join(per_run.groupby("num_envs")["seed"].count(), on="num_envs")
    curves = {n: pd.concat(series, axis=1).mean(axis=1).dropna() for n, series in runs.items()}
    return per_run, summary.reset_index().rename(columns={"seed": "seeds"}), curves


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_root", type=Path, default=Path.home() / "IsaacLab/logs/rsl_rl/unitree_go2_flat")
    parser.add_argument("--out", type=Path, default=REPO / "results/figures/parallelism_sweep.png")
    args = parser.parse_args()
    per_run, df, curves = load(args.log_root)
    per_run.to_csv(REPO / "results/processed/parallelism_sweep_runs.csv", index=False)
    df.to_csv(REPO / "results/processed/parallelism_sweep.csv", index=False)

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    labels = [f"{n}\n×{s}" for n, s in zip(df["num_envs"], df["num_steps"])]
    colors = [COLORS[n] for n in df["num_envs"]]

    ax = axes[0, 0]
    for n, s in zip(df["num_envs"], df["num_steps"]):
        ax.plot(curves[n].index, curves[n].values, color=COLORS[n], lw=2, label=f"{n} robots × {s} steps")
    ax.set(title="Training reward", xlabel="PPO update", ylabel="Mean episode reward")
    ax.legend(frameon=False, fontsize=9, loc="lower right")

    bars = [
        (axes[0, 1], "vel_error_xy", "Velocity error after training (lower is better)", "m/s", "{:.2f}"),
        (axes[1, 0], "fall_pct", "Fall rate after training (lower is better)", "% of episodes", "{:.1f}%"),
        (axes[1, 1], "train_min", "Training time (lower is better)", "minutes", "{:.1f}"),
    ]
    for ax, key, title, ylabel, fmt in bars:
        values, err = df[key], df[f"{key}_std"].fillna(0)
        drawn = ax.bar(labels, values, width=0.6, color=colors, yerr=err, ecolor=MUTED, capsize=3)
        ax.bar_label(drawn, [fmt.format(v) for v in values], padding=3, color=INK)
        ax.set(title=title, ylabel=ylabel, xlabel="Parallel robots × steps per update", ylim=(0, (values + err).max() * 1.15))

    for ax in axes.flat:
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0)
        ax.title.set_position((0, 1))
        ax.title.set_ha("left")
    fig.suptitle("Same data per update (98,304 samples), different number of robots", x=0.01, ha="left", fontsize=14,
                 fontweight="bold")
    lo, hi = df["seeds"].min(), df["seeds"].max()
    seeds = f"{lo}" if lo == hi else f"{lo}-{hi}"
    fig.text(0.01, 0.005, f"Unitree Go2, flat terrain, 300 PPO updates, {seeds} training seeds "
             "(bars: mean, whiskers: std). Velocity error and fall rate: 1,024 evaluation episodes per policy.", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.025, 1, 0.97))
    fig.savefig(args.out, dpi=150)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
