"""Linear Gaussian prior on the full pre-fixing signature."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import log_softmax

from .signature import SPOT_SCALE, VIX_SCALE
from .simulation import V0

ORDER = 3
RIDGE = 1e-3
PRIOR_LABELS = {"signature_prior": "Signature prior"}


def words(order):
    """T = elapsed months, S = scaled log spot, V = scaled VIX."""
    return ["1"] + ["".join(w) for k in range(1, order+1) for w in product("TSV", repeat=k)]


def features(prefix, order):
    """Rows are (S1,V1,...,V_{i-1},Si) in market units, before observing Vi."""
    if prefix.ndim != 2 or prefix.shape[1] % 2 != 1 or order < 1:
        raise ValueError("Expected alternating observations ending in spot and positive order")
    size = len(prefix)
    levels = [np.ones((size, 1))] + [np.zeros((size, 3**k)) for k in range(1, order+1)]

    def append(delta):
        # Chen product with exp(delta), descending to retain the old lower levels.
        segment = [levels[0]]
        for k in range(1, order+1):
            segment.append((segment[-1][:, :, None]*delta[:, None, :]).reshape(size, -1)/k)
        for k in range(order, 0, -1):
            for j in range(1, k+1):
                levels[k] += (levels[k-j][:, :, None]*segment[j][:, None, :]).reshape(size, -1)

    spot, vix = 1., V0
    zero = np.zeros(size)
    for k in range(0, prefix.shape[1], 2):
        new = prefix[:, k]
        append(np.column_stack((np.ones(size), np.log(new/spot)/SPOT_SCALE, zero)))
        spot = new
        if k+1 < prefix.shape[1]:
            new = prefix[:, k+1]
            append(np.column_stack((zero, zero, (new-vix)/VIX_SCALE)))
            vix = new
    return np.hstack(levels)


@dataclass(frozen=True)
class Prior:
    order: int
    theta: np.ndarray
    variance: float

    def log_weights(self, signature, nodes):
        prediction = signature @ self.theta
        z = (nodes-V0)/VIX_SCALE
        return log_softmax(-.5*(prediction[:, None]-z)**2/self.variance, axis=1)


def fit_priors(paths):
    """Fit each date separately. Compress repeated gridded observations by counts."""
    fitted = {name: {} for name in PRIOR_LABELS}
    for j in range(1, paths.v.shape[1]):
        data = np.empty((len(paths.v), 2*j+2))
        data[:, ::2], data[:, 1::2] = paths.x[:, :j+1], paths.v[:, :j+1]
        rows, count = np.unique(data, axis=0, return_counts=True)
        weights = count/count.sum()
        x = features(rows[:, :-1], ORDER)
        z = (rows[:, -1]-V0)/VIX_SCALE
        penalty = np.eye(x.shape[1])*RIDGE
        penalty[0, 0] = 0.
        theta = np.linalg.solve((x.T*weights)@x+penalty, x.T@(weights*z))
        variance = max(float(weights @ (z-x@theta)**2), 1e-6)
        fitted["signature_prior"][j] = Prior(ORDER, theta, variance)
    return fitted
