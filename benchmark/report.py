"""Tables and English figures for the benchmark notebook and command line."""

from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from .experiment import LABELS
from .payoffs import CONTRACTS
from .priors import PRIOR_LABELS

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
    LABELS["signature_prior"]: ("#0067be", "D", "-"),
}
FILENAMES = tuple(contract.filename for contract in CONTRACTS.values())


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


def figures(prices, output, bounds=None):
    """Separate baseline and learned priors. Show nested LP intervals at each level."""
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    with_bounds = bounds is not None and not bounds.empty
    panels = [
        ("Monthly blocks and dependence quotes", [RAW_MC, GRID_MC, STITCH, MOMENT_ONLY, MOMENT, LAG, STATE]),
        ("Order 3 regression on training paths", [RAW_MC, GRID_MC, STATE, *PRIOR_LABELS.values()]),
    ]
    short = {STITCH: "Stitching", MOMENT_ONLY: "Moment only", MOMENT: "Transfer",
             LAG: "Previous VIX", STATE: "Signed area", RAW_MC: "MC", GRID_MC: "Gridded MC"}
    for product, contract in CONTRACTS.items():
        xlabel, ylabel = contract.xlabel, contract.ylabel
        filename = contract.filename
        subset = prices[prices["product"] == product]
        if subset.empty:
            continue  # Older bundled examples contain only three products.
        generators = subset["generator"].unique()
        figure = Figure(figsize=(13, 10.6 if with_bounds else 7.4))
        axes = figure.subplots(2+int(with_bounds), len(generators), sharey="row", squeeze=False)
        figure.subplots_adjust(left=.075, right=.985, bottom=.075, top=.88, hspace=.82, wspace=.12)
        figure.text(.025, .964, product, fontsize=18, color="#152e48", weight="bold")
        for i, axrow in enumerate(axes):
            top = axrow[0].get_position().y1
            title = panels[i][0] if i < 2 else "Fixed-block price bounds"
            figure.text(.025, top+.049, title, fontsize=11, weight="bold", color="#174260")
            axrow[0].set_ylabel(ylabel, fontsize=10)
            for ax, generator in zip(axrow, generators, strict=True):
                data = subset[subset.generator == generator]
                ticks = np.sort(data.level.unique())
                if i == 2:
                    b = bounds[(bounds.generator == generator) & (bounds["product"] == product)]
                    for offset, prefix, color, label in [
                        (-1, "", "#93a5b6", "Blocks"),
                        (0, "moment_", "#3f66ae", "Blocks + 2–3"),
                        (1, "diagnostic_", "#008569", "Blocks + 2–3 + 3–4")]:
                        x = b.level + offset*.15*(ticks[1]-ticks[0])
                        ax.vlines(x, b[prefix+"lower"], b[prefix+"upper"],
                                  lw=4, color=color, label=label)
                    models = [RAW_MC, GRID_MC]
                else:
                    models = panels[i][1]
                for model in models:
                    rows = data[data.model == model].sort_values("level")
                    if rows.empty:
                        continue
                    color, marker, linestyle = STYLES[model]
                    ax.plot(rows.level, rows.price, label=short.get(model, model), color=color,
                            marker=marker, linestyle=linestyle, markersize=4, linewidth=1.6)
                ax.set(title=generator, xticks=ticks, xlabel=xlabel)
                ax.set_autoscaley_on(True)
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(axis="y", alpha=.2)
                ax.tick_params(labelsize=9)
            axrow[0].autoscale_view()
            axrow[0].set_ylim(bottom=0)
            handles, labels = axrow[0].get_legend_handles_labels()
            figure.legend(handles, labels, loc="center right", bbox_to_anchor=(.993, top+.055),
                          ncols=len(handles), columnspacing=1.15, frameon=False, fontsize=9)
        figure.savefig(directory/f"{filename}.png", dpi=150)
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
