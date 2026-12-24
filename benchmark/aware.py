"""Asian identification intervals on the quick grid, with independent test paths."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .aware_features import LEVELS, barriers, feature_map, global_map, state
from .experiment import prepare_market, interval
from .sigmmd import Ball, solve
from .simulation import GENERATORS, Paths

SEEDS = (94732, 94733, 94734)
GROUPS = {"orders": ["global4", "global5", "aug3"], "sketch": ["nys6"],
          "core": ["joint", "mixed", "soft3", "oracle_mix", "cross", "mixed3", "rbf_aug"],
          "maps": ["global3", "aug2", "extrema", "hit", "soft8", "oracle_hit", "rbf"]}


def contracts(p, forward):
    d, high, low = state(p, forward)
    loss = 1500*np.maximum(d, 0)
    return {key: (loss*hit, hit) for key, hit in
            (("max", high >= LEVELS["max"]), ("min", low >= LEVELS["min"]))}


def matrix(p, fn, flow=None):
    """Stream feature batches. Integrate over the next-spot kernel on the leaves."""
    for start in range(0, len(p.x), 2048):
        s = slice(start, start+2048)
        values = fn(Paths(p.x[s], p.v[s]))
        if not start:
            out = np.zeros((values.shape[1], flow.n)) if flow else np.zeros(values.shape[1])
        if flow:
            np.add.at(out.T, flow.leaf_choice[s], values*flow.leaf_weight[s, None])
        else:
            out += values.sum(axis=0)/len(p.x)
    return out


class Market:
    def __init__(self, i, seed, mode="quick"):
        g = GENERATORS[i]
        rng = np.random.SeedSequence(seed).spawn(len(GENERATORS))[i]
        train, test, self.gt, grid, self.flow, *_ = prepare_market(g, mode, rng)
        self.test, self.grid_test = test, grid
        self.forward = train.v.mean()
        self.cuts = barriers(self.flow.grid, self.forward)
        self.p = self.flow.grid.decode(self.flow.leaves)
        self.a, self.b = self.flow.equalities()
        self.ref = self.flow.law("stitching")
        self.info = dict(market=g.family, seed=seed, cuts=" ".join(map(str, self.cuts)))
        self.targets = {}
        raw, mapped = contracts(test, self.forward), contracts(grid, self.forward)
        for key, (cash, hit) in contracts(self.p, self.forward).items():
            c = self.flow.objective(cash)
            lo, hi = interval(c, self.a, self.b)
            self.targets[key] = (c, self.flow.objective(hit), dict(
                product=key, level=LEVELS[key], base_lo=lo, base_hi=hi,
                grid=mapped[key][0].mean(), raw=raw[key][0].mean(),
                grid_hit=mapped[key][1].mean(), raw_hit=raw[key][1].mean()))

    def build(self, name):
        if name == "nys6":
            # Nyström for the linear signature kernel: orthogonal projection
            # onto the span of 24 training signatures, without a leaf Gram matrix.
            ids = np.random.default_rng(128).choice(len(self.gt.x), 24, replace=False)
            samples = Paths(self.gt.x[ids], self.gt.v[ids])
            _, s, vt = np.linalg.svd(global_map(samples, 6), full_matrices=False)
            basis = vt[s > 1e-10].T

        def fn(paths):
            if name == "nys6":
                return global_map(paths, 6)@basis
            return feature_map(name, paths, self.forward, self.cuts)
        return matrix(self.p, fn, self.flow), matrix(self.gt, fn)

    def evaluate(self, name, f, mu, fractions, selected=""):
        ball = Ball.from_flow(self.flow, f, mu, self.ref)
        checks = []

        def fit(**kwargs):
            x, check = solve(self.a, self.b, ball, **kwargs)
            delta = abs(np.linalg.norm(f@x-mu)-ball.distance(x))
            if delta > 1e-6:
                raise RuntimeError(f"Feature reduction discrepancy {delta}")
            checks.append(dict(check, reduction=delta))
            return x

        floor = ball.distance(fit())
        reference = ball.distance(self.ref)
        previous = {}
        for alpha in sorted(fractions):
            radius = floor+alpha*(reference-floor)
            point = fit(reference=self.ref, radius=radius)
            for key, (c, hit, data) in self.targets.items():
                x, y = [fit(cost=sign*c, radius=radius) for sign in (1, -1)]
                lo, hi = c@x, c@y
                price = c@point
                before, after = previous.get(key, (price, price))
                if (lo < data["base_lo"]-.002 or hi > data["base_hi"]+.002 or
                        lo > min(before, price)+.002 or hi < max(after, price)-.002):
                    raise RuntimeError(f"Interval check failed: {name} {key}")
                previous[key] = lo, hi
                yield dict(**self.info, **data, method=name, alpha=alpha, features=len(mu),
                           rank=len(ball.target), fixed=ball.fixed, floor=floor,
                           reference=reference, radius=radius, price=price, lo=lo, hi=hi,
                           p_lo=hit@x, p_hi=hit@y, p_point=hit@point,
                           shrink=100*(1-(hi-lo)/(data["base_hi"]-data["base_lo"])),
                           selected=selected, **{k: max(t[k] for t in checks)
                                                  for k in checks[0] if k != "status"},
                           almost=sum(t["status"] == "AlmostSolved" for t in checks))


def run(i, seed, group, root):
    market = Market(i, seed)
    root.mkdir(exist_ok=True, parents=True)
    for name in GROUPS[group]:
        print(i, seed, name, flush=True)
        fractions = (.001, .01, .05) if seed == SEEDS[0] and name in ("mixed", "soft3", "oracle_mix") else (.01,)
        rows = list(market.evaluate(name, *market.build(name), fractions))
        pd.DataFrame(rows).to_csv(root/f"{i}_{seed}_{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", type=int, choices=range(3))
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--output", type=Path, default=Path("scratch/aware"))
    args = parser.parse_args()
    for i in range(3) if args.market is None else [args.market]:
        for group in GROUPS if args.group is None else [args.group]:
            for seed in SEEDS if group == "core" else SEEDS[:1]:
                run(i, seed, group, args.output)
