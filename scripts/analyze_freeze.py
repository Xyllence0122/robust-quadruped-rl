"""Survival analysis of evaluate_freeze.py output (BT1).

For every training run, command speed and frozen sensor group: Kaplan-Meier survival after the freeze,
the restricted mean survival time up to the horizon (RMST, the area under the survival curve), and the
gait measured in the second before the freeze. Robots that fell before the freeze are left out.
Robots still standing at the horizon are censored, not dropped.

Usage (any Python with pandas and matplotlib):
    python scripts/analyze_freeze.py results/raw/bt1/freeze_ab.csv [more.csv] --out results/processed/bt1
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def kaplan_meier(time: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Step function (times, survival) starting at (0, 1)."""
    order = np.argsort(time, kind="stable")
    time, event = time[order], event[order]
    at_risk = len(time)
    times, surv, s = [0.0], [1.0], 1.0
    for t in np.unique(time):
        here = time == t
        deaths = int(event[here].sum())
        if deaths:
            s *= 1 - deaths / at_risk
            times.append(float(t))
            surv.append(s)
        at_risk -= int(here.sum())
    return np.array(times), np.array(surv)


def rmst(times: np.ndarray, surv: np.ndarray, horizon: float) -> float:
    edges = np.append(times[times < horizon], horizon)
    return float(np.sum(np.diff(edges) * surv[: len(edges) - 1]))


def method_of(run: str) -> str:
    return re.sub(r"_s\d+$", "", run)


def censor(df: pd.DataFrame, horizon: float) -> pd.DataFrame:
    """Censor every robot at the horizon, also those whose rollout ran longer because they froze earlier."""
    late = df["time_s"] > horizon
    return df.assign(event=df["event"] & ~late, time_s=df["time_s"].where(~late, horizon))


def summarize(df: pd.DataFrame, horizon: float) -> pd.DataFrame:
    rows = []
    for (run, speed, frozen), g in df.groupby(["run", "speed_cmd", "frozen"]):
        kept = g[~g["fell_before_freeze"]]
        t, s = kaplan_meier(kept["time_s"].to_numpy(float), kept["event"].to_numpy(bool))
        below = s <= 0.5
        rows.append({
            "run": run, "method": method_of(run), "speed_cmd": speed, "frozen": frozen,
            "robots": len(kept), "fell_before_freeze": int(g["fell_before_freeze"].sum()),
            "fall_frac": kept["event"].mean(), "rmst_s": rmst(t, s, horizon),
            "median_s": float(t[below][0]) if below.any() else np.nan,
            "speed_before": kept["speed_before"].mean(), "height_before": kept["height_before"].mean(),
            "stance_width_before": kept["stance_width_before"].mean(),
            "touchdown_hz_before": kept["touchdown_hz_before"].mean(),
        })
    return pd.DataFrame(rows)


def gait_decision(summary: pd.DataFrame) -> pd.DataFrame:
    """BT1c rule from EXPERIMENT_PLAN.md, fixed before running: at each speed and frozen group, the best gait
    must last at least 1.5 times as long (RMST) as the worst, in the same direction in every training seed.

    passes_text_rule: the gait that is best on average is best in every seed, and beats the worst gait of
    that seed by 1.5x in every seed. passes_strict: also the same worst gait in every seed (the first
    version of this script; stricter than the written rule, noticed only after the first results)."""
    out = []
    s = summary.assign(seed=summary["run"].str.extract(r"_s(\d+)$")[0])
    for (speed, frozen), g in s[s["frozen"] != "none"].groupby(["speed_cmd", "frozen"]):
        per_seed = g.pivot_table(index="seed", columns="method", values="rmst_s")
        mean = per_seed.mean()
        best, worst = mean.idxmax(), mean.idxmin()
        ratio = per_seed[best] / per_seed[worst]
        ratio_seed_worst = per_seed[best] / per_seed.min(axis=1)
        best_everywhere = bool((per_seed.idxmax(axis=1) == best).all())
        consistent = bool(best_everywhere and (per_seed.idxmin(axis=1) == worst).all())
        out.append({"speed_cmd": speed, "frozen": frozen, "best": best, "worst": worst,
                    "rmst_best": mean[best], "rmst_worst": mean[worst],
                    "ratio_min_over_seeds": ratio.min(), "ratio_mean": ratio.mean(),
                    "best_in_every_seed": best_everywhere,
                    "passes_text_rule": bool(best_everywhere and ratio_seed_worst.min() >= 1.5),
                    "passes_strict": bool(ratio.min() >= 1.5 and consistent)})
    return pd.DataFrame(out)


def plot(df: pd.DataFrame, summary: pd.DataFrame, horizon: float, out: Path):
    speeds = sorted(df["speed_cmd"].unique())
    methods = sorted(df["run"].map(method_of).unique())
    colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(methods)))
    frozen_groups = [g for g in ["all", "imu", "joints"] if g in df["frozen"].unique()]
    fig, axes = plt.subplots(len(frozen_groups), len(speeds), figsize=(4 * len(speeds), 3.2 * len(frozen_groups)),
                             squeeze=False, sharex=True, sharey=True)
    for i, frozen in enumerate(frozen_groups):
        for j, speed in enumerate(speeds):
            ax = axes[i, j]
            for method, color in zip(methods, colors):
                for k, (run, g) in enumerate(df[(df["frozen"] == frozen) & (df["speed_cmd"] == speed)
                                                & (df["run"].map(method_of) == method)].groupby("run")):
                    kept = g[~g["fell_before_freeze"]]
                    t, s = kaplan_meier(kept["time_s"].to_numpy(float), kept["event"].to_numpy(bool))
                    ax.step(np.append(t[t < horizon], horizon), np.append(s[t < horizon], s[t < horizon][-1]), where="post", color=color, lw=1.4,
                            alpha=0.85, label=method if k == 0 else None)
            ax.set_title(f"{frozen} frozen, {speed:g} m/s", loc="left", fontsize=10, fontweight="bold")
            ax.grid(color=GRID, lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            if i == len(frozen_groups) - 1:
                ax.set_xlabel("seconds after the freeze", color=MUTED)
            if j == 0:
                ax.set_ylabel("still standing", color=MUTED)
    axes[0, -1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Survival after sensor readings freeze (one line per training seed)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument("--horizon", type=float, default=5.0)
    parser.add_argument("--out", type=Path, required=True, help="output prefix")
    args = parser.parse_args()
    df = censor(pd.concat(pd.read_csv(f) for f in args.csv), args.horizon)
    summary = summarize(df, args.horizon)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(f"{args.out}_summary.csv", index=False)
    by_method = summary.groupby(["method", "speed_cmd", "frozen"])[
        ["fall_frac", "rmst_s", "median_s", "speed_before", "height_before", "stance_width_before",
         "touchdown_hz_before"]].agg(["mean", "std"]).round(3)
    by_method.to_csv(f"{args.out}_by_method.csv")
    pd.set_option("display.width", 250)
    print(by_method.to_string())
    if summary["method"].nunique() > 1:
        decision = gait_decision(summary)
        decision.to_csv(f"{args.out}_decision.csv", index=False)
        print(decision.round(3).to_string(index=False))
    plot(df, summary, args.horizon, Path(f"{args.out}.png"))


if __name__ == "__main__":
    main()
