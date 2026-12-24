"""Finite signature kernels and conic optimization over fixed-block history flows."""

from dataclasses import dataclass

import clarabel as cl
import numpy as np
from scipy import sparse

from .priors import features
from .signature import VIX_SCALE


def embedding(paths):
    """Time, log spot, VIX through S5, then three local VV coordinates."""
    data = np.empty((len(paths.v), 9))
    data[:, ::2], data[:, 1::2] = paths.x, paths.v
    return np.column_stack((features(data, 3)[:, 1:],
                            .5*(np.diff(paths.v, axis=1)/VIX_SCALE)**2))


def interaction(flow, matrix):
    """Remove fixed-block linear forms. Return coefficients for changes from a feasible law.

    Move a history-only term to its parent, integrating over the SPX kernel.
    A term depending only on current spot and VIX has fixed expectation.
    """
    out = matrix.copy()
    for j in reversed(range(len(flow.stages))):
        stage = flow.stages[j]
        _, first = np.unique(stage.row, return_index=True)
        base = out[:, stage.ids[first]]
        out[:, stage.ids] -= base[:, stage.row]
        if j:
            parent = flow.stages[j-1]
            for row, values in zip(out, base, strict=True):
                row[parent.ids] += np.bincount(stage.parent, weights=stage.weight*values,
                                               minlength=len(parent.row))
        group = stage.spot[stage.row]*flow.blocks[j].shape[1]+stage.vix
        _, first, inverse = np.unique(group, return_index=True, return_inverse=True)
        out[:, stage.ids] -= out[:, stage.ids[first]][:, inverse.ravel()]
    return out


@dataclass
class Ball:
    matrix: np.ndarray
    target: np.ndarray
    fixed: float

    @classmethod
    def from_flow(cls, flow, matrix, target, anchor):
        # Orthogonal rotation in feature space preserves the Euclidean discrepancy.
        changes = interaction(flow, matrix)
        u, s, _ = np.linalg.svd(changes, full_matrices=False)
        basis = u[:, s > 1e-9]
        active = basis.T @ changes
        active[np.abs(active) < 1e-12] = 0.
        gap = target-matrix@anchor
        return cls(active, active@anchor+basis.T@gap,
                   np.linalg.norm(gap-basis@(basis.T@gap)))

    def distance(self, x):
        return np.hypot(self.fixed, np.linalg.norm(self.matrix@x-self.target))


def solve(eq, rhs, ball, cost=None, radius=None, reference=None, *, return_dual=False):
    """Minimize the norm, a signed payoff, or squared distance to a reference flow."""
    n = eq.shape[1]
    variable = radius is None
    size = n+int(variable)
    q = np.zeros(size)
    p = sparse.csc_matrix((size, size))
    if variable:
        q[-1] = 1.
    elif reference is not None:
        p = sparse.eye(n, format="csc")
        q = -reference
    else:
        q = cost/max(1., np.abs(cost).max())
    if not variable and radius < ball.fixed:
        raise ValueError("Radius below the fixed component")
    r = 0. if variable else np.sqrt(radius**2-ball.fixed**2)
    cone = sparse.vstack([sparse.csr_matrix((1, n)), ball.matrix])
    a = sparse.vstack([eq, -sparse.eye(n), cone], format="csc")
    if variable:
        a = sparse.hstack([a, sparse.csc_matrix(([-1.], ([len(rhs)+n], [0])),
                                               shape=(a.shape[0], 1))], format="csc")
    b = np.r_[rhs, np.zeros(n), r, ball.target]
    cones = [cl.ZeroConeT(len(rhs)), cl.NonnegativeConeT(n),
             cl.SecondOrderConeT(len(ball.target)+1)]
    settings = cl.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    settings.tol_gap_abs = settings.tol_feas = settings.tol_gap_rel = 1e-10
    result = cl.DefaultSolver(p, q, a, b, cones, settings).solve()
    x = np.asarray(result.x[:n])
    limit = np.hypot(result.x[-1], ball.fixed) if variable else radius
    checks = dict(equality=np.max(np.abs(eq@x-rhs)), negativity=max(0., -min(x)),
                  excess=max(0., ball.distance(x)-limit),
                  dual_gap=abs(result.obj_val-result.obj_val_dual),
                  dual_residual=result.r_dual)
    if str(result.status) not in ("Solved", "AlmostSolved") or max(checks.values()) > 1e-7:
        raise RuntimeError(f"{result.status}: {checks}")
    record = dict(status=str(result.status), **checks)
    if return_dual:
        # Last cone coordinates price perturbations of the feature target.
        return x, record, np.asarray(result.z)[len(rhs)+n+1:]
    return x, record
