"""Path flows with shared monthly blocks and a shared terminal-SPX kernel."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .market import QUOTE_STAGE, Equalities, condition
from .signature import VIX_SCALE, advance_area, quantise, vix_increment_squared
from .simulation import V0
from .priors import features

TILT_LAG = 0.9
TILT_AREA = 0.6
CALIBRATION_TOL = 1e-8


@dataclass(frozen=True)
class Stage:
    prefix: np.ndarray
    area: np.ndarray
    parent: np.ndarray
    weight: np.ndarray
    row: np.ndarray
    vix: np.ndarray
    spot: np.ndarray
    offset: int

    @property
    def ids(self):
        return self.offset+np.arange(len(self.row))


class PathFlow:
    """One variable for each reachable history and choice of next VIX fixing."""

    def __init__(self, blocks, grid):
        self.blocks = blocks
        self.grid = grid
        self.dimension = 0
        self.stages = []
        prefix = np.flatnonzero(blocks[0].sum(axis=(1, 2)))[:, None]
        initial = blocks[0].sum(axis=(1, 2))[prefix[:, 0]]
        area = np.zeros(len(prefix))
        parent, weight = np.arange(len(prefix)), initial
        offset = 0
        for j, block in enumerate(blocks):
            spot = prefix[:, -1]
            vix_mass = block.sum(axis=2)
            row, vix = np.nonzero(vix_mass[spot])
            self.stages.append(Stage(prefix, area, parent, weight, row, vix, spot, offset))
            histories = np.bincount(spot, minlength=len(block))
            choices = np.count_nonzero(vix_mass, axis=1)
            live = histories > 0
            self.dimension += int(((histories[live]-1)*(choices[live]-1)).sum())

            continuation = condition(block, 2)[spot[row], vix]
            parent, next_spot = np.nonzero(continuation)
            weight = continuation[parent, next_spot]
            source_row = row[parent]
            new_vix = grid.vix[j][vix[parent]]
            last_vix = grid.vix[j-1][prefix[source_row, -2]] if j else V0
            area = quantise(advance_area(grid.spot[j][spot[source_row]], last_vix,
                                        area[source_row], new_vix, grid.spot[j+1][next_spot]))
            prefix = np.column_stack((prefix[source_row], vix[parent], next_spot))
            offset += len(row)

        self.n = offset
        self.leaves = prefix
        self.leaf_weight = weight
        self.leaf_choice = self.stages[-1].offset+parent

    def equalities(self):
        rows = Equalities()
        for j, stage in enumerate(self.stages):
            history = np.arange(len(stage.prefix))
            if j:
                # The previous choice supplies each new history through a fixed SPX kernel.
                prev = self.stages[j-1].offset+stage.parent
                rows.add(np.r_[stage.row, history], np.r_[stage.ids, prev],
                         np.r_[np.ones(len(stage.ids)), -stage.weight], np.zeros(len(history)))
            else:
                rows.add(stage.row, stage.ids, 1., stage.weight)
            block = self.blocks[j].sum(axis=2)
            group = stage.spot[stage.row]*block.shape[1]+stage.vix
            rows.add(group, stage.ids, 1., block.ravel())
        return rows.matrix(self.n)

    def increment_moment(self, j=QUOTE_STAGE):
        """Linear form for the squared VIX increment ending in stage j."""
        stage = self.stages[j]
        last = self.grid.vix[j-1][stage.prefix[stage.row, -2]]
        current = self.grid.vix[j][stage.vix]
        score = np.zeros(self.n)
        score[stage.ids] = vix_increment_squared(last, current)
        return score

    def objective(self, payoff):
        return np.bincount(self.leaf_choice, weights=self.leaf_weight*payoff, minlength=self.n)

    def law(self, method, beta=0., priors=None):
        """Propagate exact path mass through independence or fitted VIX couplings."""
        fit = np.zeros(self.n)
        for j, stage in enumerate(self.stages):
            incoming = stage.weight
            if j:
                previous = self.stages[j-1].offset+stage.parent
                incoming = incoming*fit[previous]

            marginal = self.blocks[j].sum(axis=2)
            conditional = condition(marginal, 1)
            use_independence = method == "stitching" or (method == "moment_only" and j != QUOTE_STAGE)
            if use_independence or j == 0:
                fit[stage.ids] = incoming[stage.row]*conditional[stage.spot[stage.row], stage.vix]
                continue

            if priors is not None:
                # Decode observed prefixes only. Each row keeps its own incoming mass.
                prefix = np.empty_like(stage.prefix, dtype=float)
                for k, ids in enumerate(stage.prefix.T):
                    nodes = self.grid.spot if k % 2 == 0 else self.grid.vix
                    prefix[:, k] = nodes[k//2][ids]
                prior = priors[j]
                scores = prior.log_weights(features(prefix, prior.order), self.grid.vix[j])
                joint = np.zeros_like(scores)
                for spot in np.unique(stage.spot):
                    selected = (stage.spot == spot) & (incoming > 0)
                    joint[selected] = entropy_coupling(incoming[selected], marginal[spot],
                                                       scores[selected])
                fit[stage.ids] = joint[stage.row, stage.vix]
                continue

            # Group exactly by the variables in the transition kernel.
            lag_code = stage.prefix[:, -2]
            key = np.column_stack((stage.spot, lag_code))
            if method == "signature_state":
                key = np.column_stack((key, stage.area))
            groups, group = np.unique(key, axis=0, return_inverse=True)
            group = group.ravel()
            row_mass = np.bincount(group, weights=incoming)
            table = np.zeros((len(groups), marginal.shape[1]))
            current = self.grid.vix[j]
            for spot in np.unique(stage.spot):
                selected = np.flatnonzero((groups[:, 0] == spot) & (row_mass > 0))
                lag = self.grid.vix[j-1][groups[selected, 1].astype(int)]
                if method in ("moment_only", "signature_moment"):
                    # The multiplier is calibrated at 2–3, then carried to other seams.
                    log_weight = beta*vix_increment_squared(lag[:, None], current[None, :])
                else:
                    lag_score = TILT_LAG*np.clip((lag-V0)/VIX_SCALE, -2, 2)
                    if method == "signature_state":
                        lag_score += TILT_AREA*np.clip(groups[selected, 2], -2, 2)
                    log_weight = lag_score[:, None]*np.clip((current-V0)/VIX_SCALE, -2, 2)
                joint = entropy_coupling(row_mass[selected], marginal[spot], log_weight)
                table[selected] = joint/row_mass[selected, None]
            fit[stage.ids] = incoming[stage.row]*table[group[stage.row], stage.vix]
        return fit

    def terminal_mass(self, fit):
        return fit[self.leaf_choice]*self.leaf_weight


def entropy_coupling(row, col, log_weight):
    """Scale a positive kernel to the supplied margins by alternating projections."""
    active = col > 0
    if not len(row) or not np.any(active):
        if row.sum()+col.sum() < 1e-12:
            return np.zeros((len(row), len(col)))
        raise RuntimeError("The fixed block and the incoming law have different support.")
    weights = log_weight[:, active]
    # Potentials are invariant to additive row and column constants.
    weights = weights-weights.max(axis=1, keepdims=True)
    matrix = np.exp(np.maximum(weights, -700.))
    target = col[active]*row.sum()/col.sum()
    for _ in range(5000):
        matrix *= (row/matrix.sum(axis=1))[:, None]
        matrix *= (target/matrix.sum(axis=0))[None, :]
        if np.max(np.abs(matrix.sum(axis=1)-row)) < 2e-13:
            joint = np.zeros((len(row), len(col)))
            joint[:, active] = matrix
            return joint
    raise RuntimeError("Entropy projection did not converge.")


def quantile_coupling(row, col):
    """Comonotone coupling of two ordered discrete measures with equal mass."""
    right_row, right_col = np.cumsum(row), np.cumsum(col)
    left_row, left_col = right_row-row, right_col-col
    return np.maximum(np.minimum(right_row[:, None], right_col)
                      - np.maximum(left_row[:, None], left_col), 0.)


def quote_margins(flow, j=QUOTE_STAGE):
    return flow.blocks[j-1].sum(axis=0).T, flow.blocks[j].sum(axis=2)


def quote_range(flow, j=QUOTE_STAGE):
    """Exact range by monotone and antimonotone rearrangement at each SPX node."""
    left, right = quote_margins(flow, j)
    old, new = flow.grid.vix[j-1:j+1]
    score = vix_increment_squared(old[:, None], new[None, :])
    lo = sum(np.sum(quantile_coupling(a, b)*score) for a, b in zip(left, right, strict=True))
    hi = sum(np.sum(quantile_coupling(a, b[::-1])[:, ::-1]*score)
             for a, b in zip(left, right, strict=True))
    return float(lo), float(hi)


def fit_moment(flow, target):
    """Fit the single level-two moment and return the strict-interior dimension."""
    score = flow.increment_moment()
    lo, hi = quote_range(flow)
    if not lo+CALIBRATION_TOL < target < hi-CALIBRATION_TOL:
        return None, dict(lower=lo, upper=hi, target=target, status="outside strict interior",
                          beta=np.nan, fitted=np.nan, dimension=np.nan)

    left_mass, right_mass = quote_margins(flow)
    previous, current = flow.grid.vix[QUOTE_STAGE-1:QUOTE_STAGE+1]
    cash = vix_increment_squared(previous[:, None], current[None, :])

    def residual(beta):
        value = 0.
        for row, col in zip(left_mass, right_mass, strict=True):
            active = row > 0
            fit = entropy_coupling(row[active], col, beta*cash[active])
            value += np.sum(fit*cash[active])
        return value-target

    left, right = -.002, .002
    for _ in range(12):
        if residual(left) <= 0 and residual(right) >= 0:
            break
        left *= 2
        right *= 2
    else:
        raise RuntimeError("Could not bracket the entropy multiplier for an interior quote.")
    beta = brentq(residual, left, right, xtol=2e-13)
    fit = flow.law("moment_only", beta)
    fitted = float(score@fit)
    if abs(fitted-target) > CALIBRATION_TOL:
        raise RuntimeError("The level-two moment calibration missed its target.")
    return fit, dict(lower=lo, upper=hi, target=target, status="fitted", fitted=fitted,
                     beta=beta, dimension=flow.dimension-1)
