"""Validate the experiment panels, assemble CSVs and plot the Asian comparisons."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .aware import GROUPS, SEEDS
from .simulation import GENERATORS

NAMES = {"joint": "Global 3 + local VV", "global3": "Global 3", "global4": "Global 4",
         "global5": "Global 5", "nys6": "Global 6 · Nyström", "aug2": "Augmented 2",
         "aug3": "Augmented 3", "extrema": "Extrema", "cross": "Extrema × spot",
         "hit": "Other barriers", "mixed": "Other barriers × loss",
         "mixed3": "Other barriers × loss² (+ lower)", "soft3": "Smooth · 0.03",
         "soft8": "Smooth · 0.08", "rbf": "RBF on global 3", "rbf_aug": "RBF on state",
         "dual": "Dual · 6", "random": "Random · 6", "oracle_hit": "Same barriers",
         "oracle_mix": "Same barriers × loss"}
BLUE, TEAL, RED, INK = "#2357a0", "#007f75", "#ba482f", "#1a2e47"
MARKETS = ["Heston", "Volterra–Stein–Stein", "Rough Bergomi"]


def read(folder, files):
    df = pd.concat([pd.read_csv(folder/f"{file}.csv") for file in files], ignore_index=True)
    for name in ("grid", "raw"):
        df[name+"_inside"] = df[name].between(df.lo-1e-5, df.hi+1e-5)
        df[name+"_base"] = df[name].between(df.base_lo-1e-5, df.base_hi+1e-5)
        df[name+"_error"] = abs(df.price-df[name])
    df["width"] = df.hi-df.lo
    if not (df.price.between(df.lo-.002, df.hi+.002).all() and (df.width >= -.002).all()):
        raise RuntimeError("Invalid point or width")
    return df


def summary(df, keys):
    return df.groupby(keys+["product"]).agg(
        n=("width", "size"), width_bp=("width", "mean"), mean_pct=("shrink", "mean"),
        median_pct=("shrink", "median"), grid_inside=("grid_inside", "sum"),
        raw_inside=("raw_inside", "sum"), grid_mae=("grid_error", "mean"),
        raw_mae=("raw_error", "mean"), rank=("rank", "mean")).reset_index()


def finish(fig, folder, name):
    for ax in fig.axes:
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.set_axisbelow(True)
    fig.savefig(folder/f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def overview(rows, folder):
    fig, axes = plt.subplots(1, 2, figsize=(11, 8), layout="constrained", sharey=True)
    for ax, product, title in zip(axes, ("max", "min"), ("Maximum 1.20", "Minimum 0.90")):
        frame = rows[rows["product"] == product]
        ax.grid(axis="x", color="#e1e8ef")
        for y, method in enumerate(NAMES):
            series = frame[frame.method == method].shrink
            color = RED if method.startswith("oracle") else TEAL if method.startswith(("aug", "soft", "mixed")) else BLUE
            ax.plot([series.min(), series.max()], [y, y], color=color, alpha=.5, lw=2)
            ax.scatter(series.mean(), y, color=color, s=35)
        ax.set(yticks=range(len(NAMES)), yticklabels=list(NAMES.values()), xlim=(-2, 102),
               ylim=(len(NAMES)-.4, -.6), xlabel="Width reduction")
        ax.xaxis.set_major_formatter(PercentFormatter())
        ax.set_title(title, weight="bold")
    finish(fig, folder, "methods")


def holdout(df, folder):
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), layout="constrained")
    for i, g in enumerate(GENERATORS):
        for j, product in enumerate(("max", "min")):
            ax = axes[i, j]
            part = df[(df.market == g.family) & (df["product"] == product)].sort_values("level")
            x = np.arange(len(part))
            ax.vlines(x-.09, part.base_lo, part.base_hi, lw=7, color="#bac6d3", label="Blocks")
            ax.vlines(x+.09, part.lo, part.hi, lw=7, color=BLUE, label="Held-out interval")
            ax.scatter(x+.09, part.price, marker="D", s=32, edgecolor="white", color=BLUE,
                       label="Point", zorder=4)
            ax.scatter(x, part.grid, marker="o", color=INK, s=22, label="Grid MC")
            ax.scatter(x, part.raw, marker="x", color=RED, s=35, label="Raw MC")
            ax.set_xticks(x, [f"{b:.2f}" for b in part.level])
            ax.grid(axis="y", color="#e1e8ef")
            if not j:
                ax.set_ylabel(MARKETS[i]+" (bp)", weight="bold")
            if not i:
                ax.set_title(("Maximum", "Minimum")[j], weight="bold")
            if i == 2:
                ax.set_xlabel("Barrier / mean forward")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False)
    finish(fig, folder, "holdout")


def robustness(df, folder):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained", sharey=True)
    for j, product in enumerate(("max", "min")):
        rows = df[df["product"] == product]
        for method, color in zip(("mixed", "soft3", "oracle_mix"), (BLUE, TEAL, RED)):
            sub = rows[rows.method == method]
            series = sub[sub.seed == SEEDS[0]].groupby("alpha").shrink.mean()
            axes[0, j].plot(series.index*100, series, "o-", color=color, label=NAMES[method])
            series = sub[sub.alpha == .01].groupby("seed").shrink.mean()
            axes[1, j].plot(range(3), series, "o-", color=color)
        axes[0, j].set(xscale="log", xticks=[.1, 1, 5], xticklabels=["0.1%", "1%", "5%"],
                       xlabel="Fraction of distance gap", ylim=(-3, 103))
        axes[0, j].set_title(("Maximum 1.20", "Minimum 0.90")[j], weight="bold")
        axes[1, j].set(xticks=range(3), xticklabels=SEEDS, xlabel="Simulation seed")
        for ax in axes[:, j]:
            ax.grid(axis="y", color="#e1e8ef")
            ax.yaxis.set_major_formatter(PercentFormatter())
        if not j:
            for ax in axes[:, j]:
                ax.set_ylabel("Mean width reduction")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    finish(fig, folder, "sensitivity")


def report(folder, out):
    out.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "font.size": 10})
    files = [f"{i}_{seed}_{method}" for i in range(3)
             for group, methods in GROUPS.items()
             for seed in (SEEDS if group == "core" else SEEDS[:1]) for method in methods]
    data = read(folder, files+[f"{i}_94732_selection" for i in range(3)])
    data.to_csv(out/"intervals.csv", index=False)
    base = data[(data.seed == SEEDS[0]) & (data.alpha == .01)]
    if set(base.method) != set(NAMES) or len(base) != 6*len(NAMES):
        raise ValueError("Incomplete method panel")
    summary(base, ["method"]).to_csv(out/"methods.csv", index=False)
    core = data[data.method.isin(GROUPS["core"]) & (data.alpha == .01)]
    summary(core, ["method"]).to_csv(out/"seeds.csv", index=False)
    summary(data[data.seed == SEEDS[0]], ["method", "alpha"]).to_csv(
        out/"radii.csv", index=False)
    folded = read(folder, [f"folds_{i}" for i in range(3)])
    if len(folded) != 30 or folded.duplicated(["market", "product", "level"]).any():
        raise ValueError("Incomplete cross-fit panel")
    folded.to_csv(out/"barriers.csv", index=False)
    summary(folded, ["level"]).to_csv(out/"levels.csv", index=False)
    research = read(folder, ["research_mixed", "research_soft3", "research_oracle_mix"])
    research.to_csv(out/"research.csv", index=False)
    pd.read_csv(folder/"diagnostic.csv").to_csv(out/"exact.csv", index=False)
    overview(base, out)
    holdout(folded, out)
    robustness(data, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("scratch/aware"))
    parser.add_argument("--output", type=Path, default=Path("example/aware"))
    args = parser.parse_args()
    report(args.input, args.output)
