"""Aggregate independent market runs and draw the figures in SigMMD benchmark.md."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .experiment import INTERVAL_LEVEL
from .signature_bounds import MAIN
from .simulation import GENERATORS

PRODUCTS = ["VIX calendar", "Maximum trigger", "Minimum trigger"]
UNITS = ["VIX points", "bp", "bp"]
BLUE, TEAL, RED, INK = "#2357a0", "#007f75", "#ba482f", "#1a2e47"


def tables(root, mode):
    def load(name):
        return pd.concat([pd.read_csv(root/mode/g.family/f"{name}.csv") for g in GENERATORS],
                         ignore_index=True)
    prices, bounds = load("prices"), load("bounds")
    for frame in (prices, bounds):
        frame["selected"] = frame.level == frame["product"].map(INTERVAL_LEVEL)
    main = bounds[bounds.fraction == MAIN].copy()
    main["grid_inside"] = (main.grid >= main.lo-1e-6) & (main.grid <= main.hi+1e-6)
    main["raw_inside"] = (main.raw >= main.lo-1e-6) & (main.raw <= main.hi+1e-6)
    main["base_width"] = main.base_hi-main.base_lo
    summary = main.groupby(["product", "kernel"]).agg(
        contracts=("width", "size"), nondegenerate=("reduction_pct", "count"),
        mean_reduction=("reduction_pct", "mean"), median_reduction=("reduction_pct", "median"),
        base_width=("base_width", "mean"), width=("width", "mean"),
        grid_inside=("grid_inside", "sum"), raw_inside=("raw_inside", "sum"))
    summary.to_csv(root/mode/"summary.csv")
    methods = ["stitching", "moment", "prior", "global", "windows", "joint", "joint_q23"]
    errors = prices.melt(id_vars=["product", "generator", "level", "grid", "raw"],
                         value_vars=methods, var_name="method", value_name="price")
    for ref in ("raw", "grid"):
        errors[ref+"_mae"] = abs(errors.price-errors[ref])
    errors.groupby(["product", "method"])[["grid_mae", "raw_mae"]].mean().to_csv(
        root/mode/"errors.csv")
    selected = main[main.selected & (main.kernel == "joint")]
    comparison = prices[prices.selected].merge(
        selected[["product", "generator", "level", "lo", "hi", "reduction_pct"]],
        on=["product", "generator", "level"], validate="one_to_one")
    comparison.to_csv(root/mode/"selected.csv", index=False)
    return comparison, bounds


def finish(fig, root, filename):
    for ax in fig.axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
    fig.savefig(root/filename, dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def intervals(frame, root):
    fig, axes = plt.subplots(3, 3, figsize=(12, 7.6), layout="constrained")
    labels = ["Blocks", "Exact 2–3", "Exact 2–3 and 3–4", "Joint SigMMD"]
    for i, g in enumerate(GENERATORS):
        for j, (product, level) in enumerate(INTERVAL_LEVEL.items()):
            ax = axes[i, j]
            row = frame[(frame.generator == g.name) & (frame["product"] == product)].iloc[0]
            ax.grid(axis="x", color="#e5ebf2")
            for y, prefix in enumerate(("blocks_", "q23_", "both_", "")):
                ax.plot([row[prefix+"lo"], row[prefix+"hi"]], [y, y],
                        color=("#a6b2c2", "#71869e", TEAL, BLUE)[y], lw=5, solid_capstyle="round")
            ax.axvline(row.grid, color=INK, ls="--", label="Grid MC")
            ax.axvline(row.raw, color=RED, ls=":", lw=2, label="Raw MC")
            ax.scatter(row.joint, 3, s=48, marker="D", color=BLUE, edgecolor="white",
                       zorder=5, label="Joint point")
            ax.set(yticks=range(4), yticklabels=labels if not j else [], ylim=(3.6, -.6))
            if not j:
                ax.set_ylabel(g.name, weight="bold", labelpad=10)
            if not i:
                ax.set_title(f"{PRODUCTS[j]}  ·  {level:.2f}  ({UNITS[j]})", weight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
               ncol=3, frameon=False)
    finish(fig, root, "intervals.png")


def sensitivity(data, root):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained", sharey=True)
    for j, product in enumerate(INTERVAL_LEVEL):
        ax = axes[j]
        for mode, frame in data.items():
            rows = frame[frame.selected & (frame.kernel == "joint") & (frame["product"] == product)]
            for g, color in zip(GENERATORS, (BLUE, RED, TEAL)):
                group = rows[rows.generator == g.name].sort_values("fraction")
                ax.plot(group.fraction*100, group.reduction_pct, color=color,
                        ls="-" if mode == "research" else "--", marker="o", ms=4,
                        label=g.name if mode == "research" else None)
        ax.set(xscale="log", ylim=(-2, 102), xlabel="Fraction of distance gap",
               xticks=[.1, 1, 5, 25, 100], xticklabels=["0.1%", "1%", "5%", "25%", "100%"])
        ax.set_title(PRODUCTS[j], weight="bold")
        ax.yaxis.set_major_formatter(PercentFormatter())
        ax.grid(axis="y", color="#e5ebf2")
    axes[0].set_ylabel("Width reduction")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncol=3, frameon=False)
    finish(fig, root, "sensitivity.png")


def curves(frame, root):
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), layout="constrained")
    for i, g in enumerate(GENERATORS):
        for j, product in enumerate(INTERVAL_LEVEL):
            ax = axes[i, j]
            row = frame[(frame.generator == g.name) & (frame["product"] == product)].sort_values("level")
            x = row.level
            ax.fill_between(x, row.blocks_lo, row.blocks_hi, color="#e2e7ee", label="Blocks")
            ax.fill_between(x, row.lo, row.hi, color="#9fc9f1", label="Joint ball")
            for col, style, color, label in (("grid", "o-", INK, "Grid MC"),
                                              ("raw", ":", RED, "Raw MC"),
                                              ("prior", "^--", TEAL, "Signature prior"),
                                              ("joint", "D-", BLUE, "Joint point")):
                ax.plot(x, row[col], style, color=color, label=label, ms=4)
            ax.set_xticks(x)
            if not j:
                ax.set_ylabel(g.name, weight="bold")
            if not i:
                ax.set_title(f"{PRODUCTS[j]} ({UNITS[j]})", weight="bold")
            if i == 2:
                ax.set_xlabel("Strike (VIX points)" if not j else "Threshold / mean forward")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
               ncol=6, frameon=False)
    finish(fig, root, "prices.png")


def report(root):
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "font.size": 10})
    quick, qbounds = tables(root, "quick")
    research, rbounds = tables(root, "research")
    intervals(research, root)
    sensitivity({"quick": qbounds, "research": rbounds}, root)
    rows = qbounds[(qbounds.kernel == "joint") & (qbounds.fraction == MAIN)]
    prices = pd.concat([pd.read_csv(root/"quick"/g.family/"prices.csv") for g in GENERATORS])
    keys = ["generator", "product", "level"]
    curves(prices.merge(rows[keys+["lo", "hi"]], on=keys, validate="one_to_one"), root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("example/sigmmd"))
    report(parser.parse_args().output)
