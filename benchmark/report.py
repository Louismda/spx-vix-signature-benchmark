"""Tables and English figures for the benchmark notebook and command line."""

from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from .experiment import LABELS
from .payoffs import CONTRACTS

STITCH = LABELS["stitching"]
MOMENT = LABELS["signature_moment"]
MOMENT_ONLY = LABELS["moment_only"]
LAG = LABELS["lag"]
STATE = LABELS["signature_state"]
GRID_MC = "Monte Carlo on grid"
RAW_MC = "Monte Carlo"
STYLES = {
    RAW_MC: ("#454545", "o", "--"),
    GRID_MC: ("#888888", "s", ":"),
    STITCH: ("#305786", "o", "-"),
    MOMENT: ("#087D71", "^", "-"),
    MOMENT_ONLY: ("#78A19A", "v", "-."),
    LAG: ("#AE7828", "d", ":"),
    STATE: ("#9C4636", "s", "-"),
    LABELS["linear_2"]: ("#7253A3", "^", ":"),
    LABELS["linear_3"]: ("#C55391", "v", "--"),
    LABELS["linear_4"]: ("#184A83", "x", "-"),
    LABELS["softmax_4"]: ("#168257", "+", "-."),
}
FILENAMES = ("vix_calendar_3_4", "asian_put_vix_maximum", "asian_put_vix_minimum")


def error_summary(prices):
    """Mean absolute error across the displayed strike or barrier coordinates."""
    index = ["generator", "product", "level"]
    table = prices.pivot(index=index, columns="model", values="price")
    outputs = []
    for reference in (RAW_MC, GRID_MC):
        error = table.reindex(columns=[v for v in LABELS.values() if v in table]).sub(table[reference], axis=0).abs()
        summary = error.groupby(["generator", "product"], sort=False).mean().reset_index()
        outputs.append(summary.assign(reference=reference))
    return pd.concat(outputs, ignore_index=True)


def memory_summary(prices):
    """Symmetric trigger/payoff decomposition of state minus its own Markovization."""
    asian = prices[prices["product"].str.startswith("Asian")]
    index = ["generator", "product", "level"]
    table = asian.pivot(index=index, columns="model", values=["price", "probability",
                                                               "conditional_payoff"])
    p0, p1 = table["probability"][STITCH], table["probability"][STATE]
    a0, a1 = table["conditional_payoff"][STITCH], table["conditional_payoff"][STATE]
    # The decomposition is undefined when either trigger has zero probability.
    return pd.DataFrame({
        "stitch_probability": p0, "state_probability": p1,
        "stitch_conditional_payoff": a0, "state_conditional_payoff": a1,
        "trigger_effect_bp": (p1-p0)*(a0+a1)*.5,
        "severity_effect_bp": (a1-a0)*(p0+p1)*.5,
        "state_minus_own_markovization_bp": table["price"][STATE]-table["price"][STITCH],
        "state_minus_previous_vix_bp": table["price"][STATE]-table["price"][LAG],
    }).reset_index()


def figures(prices, output):
    """Save one PNG for each product, comparing all three reference markets."""
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    for (product, (xlabel, ylabel)), filename in zip(CONTRACTS.items(), FILENAMES, strict=True):
        subset = prices[prices["product"] == product]
        generators = subset["generator"].unique()
        figure = Figure(figsize=(12, 4.8), layout="constrained")
        axes = figure.subplots(1, len(generators), sharey=True, squeeze=False)
        figure.suptitle(product, fontsize=15, fontweight="bold")
        for ax, generator in zip(axes[0], generators, strict=True):
            for model, (color, marker, linestyle) in STYLES.items():
                rows = subset[(subset["generator"] == generator) & (subset["model"] == model)]
                if rows.empty:
                    continue
                rows = rows.sort_values("level")
                ax.plot(rows["level"], rows["price"], label=model, color=color,
                        marker=marker, linestyle=linestyle, markersize=4, linewidth=1.5)
            ax.set(title=generator, xlabel=xlabel)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.2)
        axes[0, 0].set_ylabel(ylabel)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=8)
        figure.savefig(directory/f"{filename}.png", dpi=210)
    error_summary(prices).to_csv(directory/"price_errors.csv", index=False)
    memory_summary(prices).to_csv(directory/"asian_memory.csv", index=False)


def width_summary(bounds):
    """Report the price-width reduction from the held-in dependence constraint."""
    if bounds.empty:
        return bounds
    base = bounds["upper"]-bounds["lower"]
    constrained = bounds["moment_upper"]-bounds["moment_lower"]
    fraction = np.divide(base-constrained, base, out=np.zeros(len(base)), where=base > 1e-8)
    return bounds.assign(width=base, moment_width=constrained, reduction_pct=100*fraction)
