"""Compare fixed-block price intervals with nested expected-signature restrictions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .bounds import compress
from .experiment import INTERVAL_LEVEL, SETTINGS, interval, prepare_market, verify_blocks
from .laws import fit_moment
from .market import standard_error
from .payoffs import payoffs
from .priors import fit_priors, words
from .sigmmd import Ball, embedding, solve
from .signature import vix_increment_squared
from .simulation import GENERATORS

KERNELS = {"global": slice(0, 39), "windows": slice(39, 42),
           "joint": slice(None), "joint_q23": slice(None)}
MAIN = .01
SWEEP = (.001, MAIN, .05, .25, 1.)


def benchmarks(flow, target, final, costs):
    eq, rhs = flow.equalities()
    for key, objective in costs.items():
        a, b, (c, q, r) = compress(flow, eq, rhs, objective, flow.increment_moment(),
                                   flow.increment_moment(3))
        row = {}
        for label, vec, goal in (("blocks", None, None), ("q23", q, target), ("both", r, final)):
            if vec is not None:
                a = sparse.vstack([a, sparse.csr_matrix(vec)], format="csr")
                b = np.r_[b, goal]
            row[label+"_lo"], row[label+"_hi"] = interval(c, a, b)
        yield key, row


def cashflows(paths, forward):
    return {(p, k): c for p, k, c, _ in payoffs(paths, forward)}


def run_market(mode, index, directory, seed=94732):
    generator = GENERATORS[index]
    market_seed = np.random.SeedSequence(seed).spawn(len(GENERATORS))[index]
    train, test, gt, gv, flow, q23, _, _ = prepare_market(generator, mode, market_seed)
    forward = train.v.mean()
    leaves = flow.grid.decode(flow.leaves)
    costs = {key: flow.objective(c) for key, c in cashflows(leaves, forward).items()
             if mode == "quick" or INTERVAL_LEVEL[key[0]] == key[1]}
    raw, grid = cashflows(test, forward), cashflows(gv, forward)
    q34 = vix_increment_squared(gt.v[:, 2], gt.v[:, 3]).mean()
    base = dict(benchmarks(flow, q23, q34, costs))
    eq, rhs = flow.equalities()
    anchor = flow.law("stitching")
    moment, _ = fit_moment(flow, q23)
    prior = flow.law("signature_prior", priors=fit_priors(gt)["signature_prior"])
    feature = np.array([flow.objective(y) for y in embedding(leaves).T])
    mu = embedding(gt).mean(axis=0)
    validation = embedding(gv).mean(axis=0)
    low = Ball.from_flow(flow, feature[:12], mu[:12], anchor)
    if len(low.target):
        raise RuntimeError("Unexpected free level-two coordinate")
    prices, bounds, diagnostics, checks = [], [], [], []
    names = words(3)[1:]+["VV12", "VV23", "VV34"]
    coordinates = dict(word=names, train=mu, test=validation, stitching=feature@anchor,
                       prior=feature@prior, moment=feature@moment)
    for (product, level), c in costs.items():
        key = product, level
        prices.append(dict(product=product, level=level, raw=raw[key].mean(),
                           raw_se=standard_error(raw[key]), grid=grid[key].mean(),
                           grid_se=standard_error(grid[key]), stitching=c@anchor, prior=c@prior,
                           moment=c@moment, **base[key]))

    for kernel, cols in KERNELS.items():
        print(generator.name, kernel, flush=True)
        a, b, ref = eq, rhs, anchor
        if kernel == "joint_q23":
            a = sparse.vstack([eq, sparse.csr_matrix(flow.increment_moment()/100)], format="csr")
            b, ref = np.r_[rhs, q23/100], moment
        f, target = feature[cols], mu[cols]
        ball = Ball.from_flow(flow, f, target, ref)

        def optimize(task, product="", level=None, fraction=None, **options):
            x, check = solve(a, b, ball, **options)
            error = abs(np.linalg.norm(f@x-target)-ball.distance(x))
            if error > 1e-7:
                raise RuntimeError("Reduced kernel changed the discrepancy")
            checks.append(dict(kernel=kernel, task=task, product=product, level=level,
                               fraction=fraction, reduction_error=error, **check))
            return x

        closest = optimize("minimum")
        floor, start = ball.distance(closest), ball.distance(ref)

        def radius(fraction):
            return floor+fraction*(start-floor)

        point = optimize("point", fraction=MAIN, radius=radius(MAIN), reference=ref)
        coordinates[kernel] = feature@point
        diagnostics.append(dict(kernel=kernel, rank=len(ball.target), fixed=ball.fixed,
                                low_fixed=low.fixed, minimum=floor, reference=start,
                                radius=radius(MAIN), point=ball.distance(point),
                                test_distance=np.linalg.norm(f@point-validation[cols]),
                                train_test=np.linalg.norm(target-validation[cols]),
                                q23=q23, q34=q34, point23=flow.increment_moment()@point,
                                point34=flow.increment_moment(3)@point,
                                block_error=verify_blocks(flow, flow.terminal_mass(point)),
                                variables=flow.n, paths=len(flow.leaves)))
        for row in prices:
            product, level = key = row["product"], row["level"]
            cost = costs[key]
            row[kernel] = cost@point
            prefix = "q23" if kernel == "joint_q23" else "blocks"
            lower, upper = row[prefix+"_lo"], row[prefix+"_hi"]
            width = upper-lower
            fractions = SWEEP if kernel == "joint" and level == INTERVAL_LEVEL[product] else (MAIN,)
            prev_lo, prev_hi = upper, lower
            for fraction in fractions:
                r = radius(fraction)
                lo, hi = [cost@optimize(label, product, level, fraction, cost=sign*cost, radius=r)
                          for label, sign in (("min", 1), ("max", -1))]
                tol = 1e-6*max(1., abs(cost).max())
                if (lo < lower-tol or hi > upper+tol or lo > hi+tol
                        or lo > prev_lo+tol or hi < prev_hi-tol
                        or (fraction >= MAIN and not lo-tol <= row[kernel] <= hi+tol)):
                    raise RuntimeError(f"Interval check failed for {key} {kernel} {fraction}")
                prev_lo, prev_hi = lo, hi
                bounds.append(dict(product=product, level=level, kernel=kernel,
                                   fraction=fraction, radius=r, base_lo=lower, base_hi=upper,
                                   lo=lo, hi=hi, width=hi-lo,
                                   reduction_pct=100*(1-(hi-lo)/width) if width > tol else np.nan,
                                   grid=row["grid"], raw=row["raw"]))
    directory.mkdir(exist_ok=True, parents=True)
    for name, rows in dict(prices=prices, bounds=bounds, diagnostics=diagnostics,
                           checks=checks, coordinates=coordinates).items():
        pd.DataFrame(rows).assign(generator=generator.name).to_csv(directory/f"{name}.csv",
                                                                  index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=SETTINGS, default="quick")
    parser.add_argument("--market", type=int, choices=range(len(GENERATORS)))
    parser.add_argument("--output", type=Path, default=Path("example/sigmmd"))
    args = parser.parse_args()
    for i, g in enumerate(GENERATORS):
        if args.market in (i, None):
            run_market(args.mode, i, args.output/args.mode/g.family)
