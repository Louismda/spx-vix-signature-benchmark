"""Fit one set of dispersion-constrained blocks to synthetic vanilla data."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from .simulation import Paths, TENOR
from .signature import vix_increment_squared

TOLERANCE = 1e-8
QUOTE_STAGE = 2  # Zero-based stage of the third fixing.
VANILLA_SLACK = .25  # Average extra weighted quote error for selecting among fits.
INTERIOR_MARGIN = .05  # VIX points squared on each side of the observed quote.


@dataclass(frozen=True)
class Grid:
    spot: tuple
    vix: tuple
    vix_cuts: tuple

    def decode(self, path_ids):
        """Read alternating SPX and VIX index columns."""
        x = np.column_stack([nodes[path_ids[:, 2*j]] for j, nodes in enumerate(self.spot)])
        v = np.column_stack([nodes[path_ids[:, 2*j+1]] for j, nodes in enumerate(self.vix)])
        return Paths(x, v)

    def map(self, paths):
        """Map test paths to the same grid without refitting it."""
        columns = []
        for j, spot in enumerate(self.spot):
            columns.append(np.abs(paths.x[:, j, None] - spot).argmin(axis=1))
            if j < len(self.vix):
                columns.append(np.searchsorted(self.vix_cuts[j], paths.v[:, j], side="right"))
        return self.decode(np.column_stack(columns))


def make_grid(train, vix_nodes):
    # Keep a common SPX core, with expanding wings to permit both moment identities.
    core = np.array([-.20, -.13, -.085, -.045, 0., .045, .085, .13, .20])
    wings = np.array([-.55, .55])
    spot = tuple(np.exp(np.r_[wings[:1]*(1+.22*j), core, wings[1:]*(1+.22*j)])
                 for j in range(train.x.shape[1]))
    vix, cuts = [], []
    for sample in train.v.T:
        edges = np.quantile(sample, np.arange(1, vix_nodes)/vix_nodes)
        bins = np.searchsorted(edges, sample, side="right")
        count = np.bincount(bins, minlength=vix_nodes)
        vix.append(np.bincount(bins, weights=sample, minlength=vix_nodes)/count)
        cuts.append(edges)
    return Grid(spot, tuple(vix), tuple(cuts))


def cashflow(values, strike, kind):
    if kind == "forward":
        return values
    return np.maximum((values-strike) if kind == "call" else (strike-values), 0.)


def standard_error(values):
    return float(np.std(values, ddof=1)/np.sqrt(len(values)))


def quotes_from_mc(train):
    """Use one sample for the vanilla quotes and the separate dependence quote."""
    rows = []
    for asset, paths in (("SPX", train.x), ("VIX", train.v)):
        for j, values in enumerate(paths.T):
            forward = 1. if asset == "SPX" else values.mean()
            ratios = (.85, .91, .96, 1., 1.04, 1.09, 1.16) if asset == "SPX" else (
                .65, .8, .9, 1., 1.1, 1.25, 1.5)
            quotes = [(ratio*forward, "put" if ratio < 1 else "call") for ratio in ratios]
            if asset == "VIX":
                quotes.append((0., "forward"))
            for strike, kind in quotes:
                cash = cashflow(values, strike, kind)
                se = standard_error(cash)
                rows.append(dict(asset=asset, fixing=j+1, strike=strike, kind=kind,
                                 target=cash.mean(), mc_se=se, weight=1/max(se, .0002)))
    return pd.DataFrame(rows)


def condition(values, axis):
    mass = values.sum(axis=axis, keepdims=True)
    return np.divide(values, mass, out=np.zeros_like(values), where=mass > 0)


def moment_values(x, v, y):
    ratio = y/x
    return (ratio-1)/.05, (-2*np.log(ratio)/TENOR-v*v)/.04


def block_edges(x, v, y):
    """Use the convex log-contract envelope to screen infeasible (SPX,VIX) rows."""
    log = -2*np.log(y)/TENOR
    shift = 2*np.log(x)/TENOR
    lo = np.interp(x, y, log)+shift
    hi = np.interp(x, y[[0,-1]], log[[0,-1]])+shift
    valid = ((x[:, None] > y[0]) & (x[:, None] < y[-1])
             & (v**2 > lo[:, None]+1e-10) & (v**2 < hi[:, None]-1e-10))
    i, j = np.nonzero(valid)
    return np.repeat(i, len(y)), np.repeat(j, len(y)), np.tile(np.arange(len(y)), len(i))


class Equalities:
    """Sparse coefficient rows with a separate right-hand side."""

    def __init__(self):
        self.rows, self.columns, self.values, self.targets = [], [], [], []

    def add(self, row, column, value, target):
        row, column, value = np.broadcast_arrays(row, column, value)
        self.rows.extend(row.ravel()+len(self.targets))
        self.columns.extend(column.ravel())
        self.values.extend(value.ravel())
        self.targets.extend(np.atleast_1d(target))

    def matrix(self, n):
        shape = (len(self.targets), n)
        return (sparse.csr_matrix((self.values, (self.rows, self.columns)), shape=shape),
                np.array(self.targets, dtype=float))


def solve_lp(cost, eq, target, method="highs", **kwargs):
    fit = linprog(cost, A_eq=eq, b_eq=target, bounds=(0, None), method=method,
                  options={"primal_feasibility_tolerance": 1e-9,
                           "dual_feasibility_tolerance": 1e-9}, **kwargs)
    if not fit.success:
        raise RuntimeError(f"Linear programme failed: {fit.message}")
    if np.max(np.abs(eq @ fit.x-target)) > TOLERANCE:
        raise RuntimeError("The LP solution violates an equality beyond tolerance.")
    return fit


def fit_blocks(train, grid, quotes, dependence_target):
    """Minimise weighted absolute vanilla price errors with exact block identities."""
    rows, layouts, offset = Equalities(), [], 0
    for j, vix in enumerate(grid.vix):
        x, y = grid.spot[j:j+2]
        ix, iv, iy = block_edges(x, vix, y)
        ids = offset+np.arange(len(ix))
        group = ix*len(vix)+iv
        zero = np.zeros(len(x)*len(vix))
        martingale, log_contract = moment_values(x[ix], vix[iv], y[iy])
        rows.add(group, ids, martingale, zero)
        rows.add(group, ids, log_contract, zero)
        # Exact VIX bin masses also preserve every forward, since nodes are bin means.
        bins = np.searchsorted(grid.vix_cuts[j], train.v[:, j], side="right")
        vix_mass = np.bincount(bins, minlength=len(vix))/len(bins)
        rows.add(iv, ids, 1., vix_mass)
        if j == 0:
            rows.add(0, ids, x[ix], 1.)
        else:
            _, _, prev_y, prev_ids = layouts[-1]
            rows.add(np.r_[prev_y, ix], np.r_[prev_ids, ids],
                     np.r_[np.ones(len(prev_ids)), -np.ones(len(ids))], np.zeros(len(x)))
        layouts.append((ix, iv, iy, ids))
        offset += len(ids)

    block_columns = offset
    # Reserve room for the observed moment inside the attainable range. Each
    # witness couples VIX 2 and 3 at their shared SPX node. Their average matches
    # the quote exactly, while the two witnesses certify a strict interior.
    _, prev_v, prev_y, prev_ids = layouts[QUOTE_STAGE-1]
    cur_x, cur_v, _, cur_ids = layouts[QUOTE_STAGE]
    old = grid.vix[QUOTE_STAGE-1]
    new = grid.vix[QUOTE_STAGE]
    shape = len(grid.spot[QUOTE_STAGE]), len(old), len(new)
    spot, previous, current = np.indices(shape).reshape(3, -1)
    for sign in (-1, 1):
        ids = offset+np.arange(len(spot))
        for group, block_group, block_ids, size in (
            (spot*len(old)+previous, prev_y*len(old)+prev_v, prev_ids, shape[0]*len(old)),
            (spot*len(new)+current, cur_x*len(new)+cur_v, cur_ids, shape[0]*len(new)),
        ):
            rows.add(np.r_[group, block_group], np.r_[ids, block_ids],
                     np.r_[np.ones(len(ids)), -np.ones(len(block_ids))], np.zeros(size))
        score = vix_increment_squared(old[previous], new[current])
        rows.add(0, ids, score, dependence_target+sign*INTERIOR_MARGIN)
        offset += len(ids)

    eq, target = rows.matrix(offset)
    vanilla = Equalities()
    for quote in quotes.itertuples(index=False):
        j = quote.fixing-1
        if quote.asset == "VIX":
            _, iv, _, ids = layouts[j]
            nodes = grid.vix[j][iv]
        elif j == 0:
            ix, _, _, ids = layouts[0]
            nodes = grid.spot[0][ix]
        else:
            _, _, iy, ids = layouts[j-1]
            nodes = grid.spot[j][iy]
        vanilla.add(0, ids, cashflow(nodes, quote.strike, quote.kind)*quote.weight,
                    quote.target*quote.weight)
    quote_matrix, quoted = vanilla.matrix(offset)
    p = select_block_mass(eq, target, quote_matrix, quoted, layouts, grid, grid.map(train))
    blocks = []
    for j, (ix, iv, iy, ids) in enumerate(layouts):
        shape = (len(grid.spot[j]), len(grid.vix[j]), len(grid.spot[j+1]))
        block = np.zeros(shape)
        block[ix, iv, iy] = p[ids]
        # Close seams at machine precision by rescaling each current-SPX row.
        mass = block.sum(axis=(1, 2)) if j == 0 else blocks[-1].sum(axis=(0, 1))
        old = block.sum(axis=(1, 2))
        if np.any((mass > TOLERANCE) & (old == 0)):
            raise RuntimeError("The vanilla solution lost an occupied SPX row.")
        block *= np.divide(mass, old, out=np.zeros_like(old), where=old > 0)[:, None, None]
        blocks.append(block)
    fitted = p.copy()
    fitted[:block_columns] = np.concatenate([block[ix, iv, iy] for block, (ix, iv, iy, _)
                                              in zip(blocks, layouts, strict=True)])
    if np.max(np.abs(eq @ fitted-target)) > TOLERANCE:
        raise RuntimeError("The calibrated blocks violate a mass or moment identity.")
    prices = (quote_matrix @ fitted)/quotes.weight.to_numpy()
    return tuple(blocks), quotes.assign(fitted=prices, error=prices-quotes.target)


def empirical_pair(mapped, grid, fixing, date):
    """Joint frequencies of S_date and V_fixing after mapping to the same grid."""
    x, v = grid.spot[date], grid.vix[fixing]
    i = np.searchsorted(x, mapped.x[:, date])
    k = np.searchsorted(v, mapped.v[:, fixing])
    counts = np.bincount(i*len(v)+k, minlength=len(x)*len(v))
    return counts.reshape(len(x), len(v))/len(i)


def pair_diagnostics(blocks, grid, train, test):
    """Compare fitted leverage with training and independent test frequencies."""
    def corr(pair, x, v):
        dx, dv = x-x@pair.sum(axis=1), v-v@pair.sum(axis=0)
        return (dx @ pair @ dv)/np.sqrt((dx**2 @ pair.sum(axis=1))*(dv**2 @ pair.sum(axis=0)))

    for j, block in enumerate(blocks):
        for date, pair in ((j, block.sum(axis=2)), (j+1, block.sum(axis=0).T)):
            x, v = grid.spot[date], grid.vix[j]
            ref = empirical_pair(train, grid, j, date)
            held = empirical_pair(test, grid, j, date)
            yield dict(vix_fixing=j+1, spot_date=date+1, fitted_corr=corr(pair, x, v),
                       train_corr=corr(ref, x, v), test_corr=corr(held, x, v),
                       train_l1=np.abs(pair-ref).sum(), test_l1=np.abs(pair-held).sum())


def select_block_mass(eq, target, quotes, quoted, layouts, grid, grid_train):
    """Prefer the observed training pair laws within the vanilla error budget."""
    def absolute_error(matrix):
        return sparse.vstack((matrix, -matrix), format="csr")

    n, m = eq.shape[1], len(quoted)
    quote_slack = -sparse.eye(m, format="csr")
    quote_inequalities = sparse.hstack((absolute_error(quotes),
                                       sparse.vstack((quote_slack, quote_slack))), format="csr")
    quote_rhs = np.r_[quoted, -quoted]
    eq_with_slack = sparse.hstack((eq, sparse.csr_matrix((len(target), m))), format="csr")
    first = solve_lp(np.r_[np.zeros(n), np.ones(m)], eq_with_slack, target,
                     A_ub=quote_inequalities, b_ub=quote_rhs)

    # Match both SPX/VIX pair laws softly. The gridded training law itself
    # generally violates the conditional martingale and log-contract identities.
    residuals = Equalities()
    for j, (ix, iv, iy, ids) in enumerate(layouts):
        for date, spots in ((j, ix), (j+1, iy)):
            pair = empirical_pair(grid_train, grid, j, date)
            residuals.add(spots*pair.shape[1]+iv, ids, 1., pair.ravel())
            if date == j:
                # A mass error alone ignores how far probability moves on the SPX grid.
                # Preserve the standardized first SPX moment in each VIX bin too.
                sx = grid_train.x[:, j]
                z = (grid.spot[j]-sx.mean())/max(sx.std(), 1e-12)
                residuals.add(iv, ids, z[ix], z @ pair)
    penalty, observed = residuals.matrix(n)
    r = len(observed)
    budget = sparse.csr_matrix((np.ones(m), (np.zeros(m), n+np.arange(m))), shape=(1, n+m))
    quote_rows = sparse.vstack((quote_inequalities, budget), format="csr")
    penalty_slack = -sparse.eye(r, format="csr")
    penalty_rows = sparse.hstack((absolute_error(penalty), sparse.csr_matrix((2*r, m)),
                                  sparse.vstack((penalty_slack, penalty_slack))), format="csr")
    inequalities = sparse.vstack((sparse.hstack((quote_rows, sparse.csr_matrix((2*m+1, r)))),
                                   penalty_rows), format="csr")
    extended = sparse.hstack((eq_with_slack, sparse.csr_matrix((len(target), r))), format="csr")
    rhs = np.r_[quote_rhs, first.fun+m*VANILLA_SLACK, observed, -observed]
    fit = solve_lp(np.r_[np.zeros(n+m), np.ones(r)], extended, target, A_ub=inequalities, b_ub=rhs)
    if np.max(inequalities@fit.x-rhs) > TOLERANCE:
        raise RuntimeError("The LP solution violates a quote or regularization inequality.")
    return fit.x[:n]


def make_blocks(path_ids, mass, grid):
    """Recover every overlapping block from a path law, for numerical checks."""
    result = []
    for j, vix in enumerate(grid.vix):
        shape = (len(grid.spot[j]), len(vix), len(grid.spot[j+1]))
        labels = np.ravel_multi_index(path_ids[:, 2*j:2*j+3].T, shape)
        result.append(np.bincount(labels, weights=mass, minlength=np.prod(shape)).reshape(shape))
    return result
