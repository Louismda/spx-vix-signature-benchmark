"""Select coordinates using conic dual exposures on other barrier contracts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .aware import Market, SEEDS
from .aware_features import state
from .sigmmd import Ball, interaction, solve


def select(market):
    f, mu = market.build("mixed")
    anchor = market.ref
    live = interaction(market.flow, f)
    indices = np.flatnonzero(np.max(np.abs(live), axis=1) > 1e-10)
    # Keep original coordinates (including any linear dependencies) for interpretation.
    ball = Ball(live[indices], (mu+(live-f)@anchor)[indices], 0.)
    a, b = market.a, market.b
    minimum = ball.distance(solve(a, b, ball)[0])
    radius = minimum+.01*(ball.distance(anchor)-minimum)
    d, high, low = state(market.p, market.forward)
    loss = np.maximum(d, 0)
    labels = [f"{family}_{cut:.2f}_{term}" for term in ("hit", "cross")
              for cut in market.cuts for family in ("max", "min")]
    # Use one nonconstant training event per family, closest to 50% under stitching.
    mass = market.flow.terminal_mass(anchor)
    scores = np.zeros(len(indices))
    calibration = []
    for family, v in (("max", high), ("min", low)):
        cut = min(market.cuts, key=lambda z: abs(mass@(v >= z)-.5))
        calibration.append(f"{family}_{cut:.2f}")
        cost = market.flow.objective(loss*(v >= cut))
        for sign in (-1, 1):
            _, _, dual = solve(a, b, ball, cost=sign*cost, radius=radius, return_dual=True)
            scores += abs(dual)
    size = min(6, len(indices))
    best = indices[np.argsort(-scores, kind="stable")[:size]]
    random = np.random.default_rng(814).choice(indices, size, replace=False)
    for name, ids in (("dual", best), ("random", random)):
        selected = " ".join(labels[i] for i in ids)
        print(market.info["market"], name, selected, flush=True)
        for row in market.evaluate(name, f[ids], mu[ids], (.01,), selected):
            yield dict(row, pilot=" ".join(calibration))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("scratch/aware"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        data = list(select(Market(i, SEEDS[0])))
        pd.DataFrame(data).to_csv(args.output/f"{i}_94732_selection.csv", index=False)
