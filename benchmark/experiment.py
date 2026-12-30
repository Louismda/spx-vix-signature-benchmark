"""Run the same calibration and pricing protocol for every reference market."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse

from .bounds import compress
from .laws import CALIBRATION_TOL, PathFlow, fit_moment, quote_range
from .market import (QUOTE_STAGE, pair_diagnostics, fit_blocks, make_blocks, make_grid, quotes_from_mc,
                     solve_lp, standard_error)
from .payoffs import CONTRACTS, payoffs
from .precision import precision_checks
from .priors import PRIOR_LABELS, RIDGE, fit_priors, words
from .signature import WORDS, tensor, vix_increment_squared
from .simulation import GENERATORS, simulate

# Training paths, independent pricing paths, steps per day, VIX bins per date.
SETTINGS = {
    "quick": (25_000, 55_000, 1, 3),
    "research": (100_000, 200_000, 2, 4),
    "precise": (200_000, 400_000, 4, 5),
}
LABELS = {"stitching": "Guyon stitching / own Markovization",
          "moment_only": "Level-2 moment only",
          "signature_moment": "Level-2 moment + transfer",
          "lag": "Previous VIX",
          "signature_state": "Level-2 state", **PRIOR_LABELS}


def verify_blocks(flow, mass):
    reconstructed = make_blocks(flow.leaves, mass, flow.grid)
    error = max(np.abs(a-b).sum() for a, b in zip(flow.blocks, reconstructed, strict=True))
    if error > 1e-8:
        raise RuntimeError(f"A fitted law changed the common blocks by {error:.3g}.")
    return error


def record_payoffs(model, paths, forward, mass=None):
    records = []
    for product, level, cash, hit in payoffs(paths, forward):
        price = float(cash.mean() if mass is None else mass@cash)
        probability = float(hit.mean() if mass is None else mass@hit)
        records.append(dict(model=model, product=product, level=level, price=price,
                            probability=probability,
                            conditional_payoff=price/probability if probability else np.nan,
                            mc_se=standard_error(cash) if mass is None else 0.))
    return records


def interval(objective, eq, target):
    """Compute both endpoints and check the primal objective against its dual."""
    scale = max(np.abs(objective).max(), 1.)
    endpoints = []
    for sign in (1, -1):
        cost = sign*objective/scale
        result = solve_lp(cost, eq, target, method="highs-ipm")
        dual = result.eqlin.marginals
        if (np.max(eq.T @ dual-cost) > 2e-8
                or abs(float(target @ dual)-result.fun) > 2e-8):
            raise RuntimeError("The bound failed its numerical dual check.")
        endpoints.append(sign*result.fun*scale)
    return endpoints


def prepare_market(generator, mode, seed):
    """Only training observations determine the grid, quotes and monthly blocks."""
    n_train, n_test, steps, vix_nodes = SETTINGS[mode]
    train_seed, test_seed = seed.spawn(2)
    train = simulate(generator, n_train, train_seed, steps)
    test = simulate(generator, n_test, test_seed, steps)

    start = perf_counter()
    grid = make_grid(train, vix_nodes)
    quotes = quotes_from_mc(train)
    grid_train = grid.map(train)
    squared = vix_increment_squared(grid_train.v[:, 1], grid_train.v[:, 2])
    target = float(squared.mean())
    blocks, vanilla = fit_blocks(train, grid, quotes, target)
    calibration = [dict(step="Common block calibration (MOT)", seconds=perf_counter()-start)]
    start = perf_counter()
    flow = PathFlow(blocks, grid)
    calibration.append(dict(step="Common path support", seconds=perf_counter()-start))
    grid_test = grid.map(test)
    return train, test, grid_train, grid_test, flow, target, vanilla, calibration


def fit_laws(flow, grid_train, target, calibration):
    """Fit the six ways of connecting the same monthly blocks."""
    start = perf_counter()
    priors = fit_priors(grid_train)
    calibration.append(dict(step="Fit signature prior", seconds=perf_counter()-start))
    coefficients = []
    for name, stages in priors.items():
        for j, prior in stages.items():
            for word, value in zip(words(prior.order), prior.theta, strict=True):
                coefficients.append(dict(model=LABELS[name], fixing=j+1, word=word,
                                         coefficient=value, variance=prior.variance))
    policies = {}
    for method in LABELS:
        start = perf_counter()
        if method in priors:
            policies[method] = flow.law(method, priors=priors[method])
        elif method == "moment_only":
            policies[method], dependence = fit_moment(flow, target)
        elif method == "signature_moment":
            policies[method] = flow.law(method, dependence["beta"]) if policies["moment_only"] is not None else None
        else:
            policies[method] = flow.law(method)
        calibration.append(dict(step=LABELS[method], seconds=perf_counter()-start))
    return policies, coefficients, dependence


def price_bounds(flow, leaves, forward, bounds, target, final_target, feasible, final_feasible):
    """Compare fixed blocks, one observed moment and two observed moments."""
    if not bounds:
        return []
    bounds_table = []
    eq, rhs = flow.equalities()
    quote_vector = flow.increment_moment()
    final_vector = flow.increment_moment(QUOTE_STAGE + 1)
    for product, level, cash, _ in payoffs(leaves, forward):
        if bounds == "selected" and level != CONTRACTS[product].selected:
            continue
        reduced, totals, (cost, q23, q34) = compress(
            flow, eq, rhs, flow.objective(cash), quote_vector, final_vector)
        constrained = sparse.vstack([reduced, sparse.csr_matrix(q23)], format="csr")
        diagnostic = sparse.vstack([constrained, sparse.csr_matrix(q34)], format="csr")
        lo, hi = interval(cost, reduced, totals)
        low_moment, high_moment = interval(cost, constrained, np.r_[totals, target]) if feasible else (
            np.nan, np.nan)
        diag_lo, diag_hi = np.nan, np.nan
        if feasible and final_feasible:
            diag_lo, diag_hi = interval(cost, diagnostic, np.r_[totals, target, final_target])
        bounds_table.append(dict(product=product, level=level, lower=lo, upper=hi,
                                 moment_lower=low_moment, moment_upper=high_moment,
                                 diagnostic_lower=diag_lo, diagnostic_upper=diag_hi))
    return bounds_table


def run_market(generator, mode, seed, bounds):
    train, test, grid_train, grid_test, flow, target, vanilla, calibration = prepare_market(
        generator, mode, seed
    )
    grid, blocks = flow.grid, flow.blocks
    leaves = grid.decode(flow.leaves)
    forward = train.v.mean()
    squared = vix_increment_squared(grid_train.v[:, 1], grid_train.v[:, 2])

    policies, coefficients, dependence = fit_laws(flow, grid_train, target, calibration)
    prices = record_payoffs("Monte Carlo", test, forward)
    prices += record_payoffs("Monte Carlo on grid", grid_test, forward)
    quote_vector = flow.increment_moment()
    path_tensor = tensor(leaves)
    base_tensor = None
    signatures, checks = [], []
    for method, fit in policies.items():
        if fit is None:
            continue
        mass = flow.terminal_mass(fit)
        residual = verify_blocks(flow, mass)
        quote = quote_vector@fit
        if method in ("moment_only", "signature_moment") and abs(quote-target) > 1e-8:
            raise RuntimeError("The fitted law missed the held-in moment.")
        checks.append(dict(model=LABELS[method], block_l1_error=residual, vix_23_squared=quote))
        expected = mass@path_tensor
        if base_tensor is None:
            base_tensor = expected
        if np.max(np.abs(expected-base_tensor)) > 1e-8:
            raise RuntimeError("The proven fixed-block signature invariant failed.")
        signatures.extend(dict(model=LABELS[method], word=word, mean=value)
                          for word, value in zip(WORDS, expected, strict=True))
        prices += record_payoffs(LABELS[method], leaves, forward, mass)
    for label, paths in (("Training Monte Carlo", train), ("Training Monte Carlo on grid", grid_train),
                         ("Test Monte Carlo on grid", grid_test)):
        signature_mean = tensor(paths).mean(axis=0)
        signatures.extend(dict(model=label, word=word, mean=value)
                          for word, value in zip(WORDS, signature_mean, strict=True))
    mc_tensor_gap = float(np.max(np.abs(base_tensor-tensor(grid_train).mean(axis=0))))
    dependence.update(global_grid_target_max_abs_error=mc_tensor_gap)

    dependence.update(raw_target=float(vix_increment_squared(train.v[:, 1], train.v[:, 2]).mean()),
                      target_mc_se=standard_error(squared))
    dimensions = [
        dict(constraints="Fixed blocks and SPX kernels", dimension=flow.dimension, status="feasible"),
        dict(constraints="Plus redundant global level-2 tensor (same fixed-block target)",
             dimension=flow.dimension, status="feasible"),
        dict(constraints="Plus exact training-grid global level-2 tensor",
             dimension=flow.dimension if mc_tensor_gap <= 1e-8 else np.nan,
             status="feasible within tolerance" if mc_tensor_gap <= 1e-8 else "incompatible"),
        dict(constraints="Plus observed VIX 2–3 level-2 moment", dimension=dependence["dimension"], status=dependence["status"]),
    ]
    # The 3–4 moment is supplied only to a separate interval diagnostic.
    next_stage = QUOTE_STAGE+1
    final_target = float(vix_increment_squared(grid_train.v[:, 2], grid_train.v[:, 3]).mean())
    final_lo, final_hi = quote_range(flow, next_stage)
    final_feasible = final_lo+CALIBRATION_TOL < final_target < final_hi-CALIBRATION_TOL
    dimensions.append(dict(constraints="Plus both VIX 2–3 and 3–4 level-2 moments",
                           dimension=flow.dimension-2 if final_feasible else np.nan,
                           status="fitted" if final_feasible else "outside strict interior"))
    dependence.update(paths=len(flow.leaves), flow_variables=flow.n,
                      diagnostic_34_lower=final_lo, diagnostic_34_upper=final_hi,
                      diagnostic_34_target=final_target)
    bounds_table = price_bounds(flow, leaves, forward, bounds, target, final_target,
                                policies["moment_only"] is not None, final_feasible)

    return {name: pd.DataFrame(records).assign(generator=generator.name)
            for name, records in dict(prices=prices, calibration=calibration, checks=checks,
                                      precision=list(precision_checks(train, test, grid_test, forward)),
                                      signature_coefficients=coefficients,
                                      pairs=list(pair_diagnostics(blocks, grid, grid_train, grid_test)),
                                      signatures=signatures, dimensions=dimensions, vanilla=vanilla,
                                      dependence=[dependence], bounds=bounds_table).items()}


def run(mode="quick", bounds="selected", output="results", seed=94732):
    """Run reproducibly and save tables after each completed model."""
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    (directory/"settings.json").write_text(json.dumps(dict(
        mode=mode, seed=seed, bounds=bounds, signature_ridge=RIDGE, block_target="training_pairs",
        training_paths=SETTINGS[mode][0], test_paths=SETTINGS[mode][1],
        steps_per_day=SETTINGS[mode][2], vix_nodes_per_fixing=SETTINGS[mode][3],
    ), indent=2)+"\n", encoding="utf-8")
    accumulated = {}
    for generator, market_seed in zip(GENERATORS, np.random.SeedSequence(seed).spawn(3), strict=True):
        print(f"Calibrating {generator.name}...", flush=True)
        tables = run_market(generator, mode, market_seed, bounds)
        for key, table in tables.items():
            accumulated.setdefault(key, []).append(table)
            pd.concat(accumulated[key], ignore_index=True).to_csv(directory/f"{key}.csv", index=False)
    return {key: pd.concat(parts, ignore_index=True) for key, parts in accumulated.items()}
