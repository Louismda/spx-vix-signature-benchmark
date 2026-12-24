"""Cross-fit the two families of five barriers, keeping equivalent cuts together."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .aware import Market, SEEDS
from .experiment import interval
from .payoffs import MAX_LEVELS, MIN_LEVELS, payoffs


def split(nodes):
    # Identical comparison vectors imply identical events for either extremum.
    codes = {}
    for value in sorted(set(MAX_LEVELS+MIN_LEVELS)):
        code = (nodes >= value).tobytes()
        codes.setdefault(code, []).append(value)
    groups = list(codes.values())
    for fold in (0, 1):
        train = tuple(g[0] for g in groups[1-fold::2])
        test = [v for g in groups[fold::2] for v in g]
        yield fold, train, test


def sweep(i):
    m = Market(i, SEEDS[0])
    panels = [list(payoffs(p, m.forward)) for p in (m.p, m.grid_test, m.test)]
    for fold, cuts, held in split(np.array(m.flow.grid.vix)/m.forward):
        print(i, fold, cuts, held, flush=True)
        m.cuts = cuts
        m.info["cuts"] = " ".join(map(str, cuts))
        m.targets.clear()
        for (product, level, cash, hit), grid_row, raw_row in zip(*panels, strict=True):
            if not product.startswith("Asian") or level not in held:
                continue
            key = "max" if product.endswith("maximum") else "min"
            cost = m.flow.objective(cash)
            lo, hi = interval(cost, m.a, m.b)
            m.targets[key, level] = (cost, m.flow.objective(hit), dict(
                product=key, level=level, base_lo=lo, base_hi=hi, fold=fold,
                grid=grid_row[2].mean(), raw=raw_row[2].mean(),
                grid_hit=grid_row[3].mean(), raw_hit=raw_row[3].mean()))
        yield from m.evaluate("mixed", *m.build("mixed"), (.01,))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("scratch/aware"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for index in range(3):
        pd.DataFrame(list(sweep(index))).to_csv(args.output/f"folds_{index}.csv", index=False)
