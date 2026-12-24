"""Finite feature maps for the Asian experiments. All paths use market units."""

import numpy as np
from scipy.special import expit

from .priors import features
from .signature import SPOT_SCALE, VIX_SCALE
from .simulation import V0

LEVELS = {"max": 1.20, "min": .90}


def signature(increments, order):
    """Chen updates for straight segments in any number of channels."""
    n, _, d = increments.shape
    levels = [np.ones((n, 1))]+[np.zeros((n, d**i)) for i in range(1, order+1)]
    for delta in increments.transpose(1, 0, 2):
        segment = [levels[0]]
        for k in range(1, order+1):
            segment.append((segment[-1][:, :, None]*delta[:, None, :]).reshape(n, -1)/k)
        for k in range(order, 0, -1):
            for j in range(1, k+1):
                levels[k] += (levels[k-j][:, :, None]*segment[j][:, None, :]).reshape(n, -1)
    return np.column_stack(levels[1:])


def augmented(p, order):
    """Add cumulative centered spot, running high and running low at the four fixings."""
    inc = np.zeros((len(p.x), 9, 6))
    inc[:, ::2, 0] = 1.
    inc[:, ::2, 1] = np.diff(np.log(p.x), axis=1, prepend=0.)/SPOT_SCALE
    inc[:, 1::2, 2] = np.diff(p.v, axis=1, prepend=V0)/VIX_SCALE
    inc[:, :8:2, 3] = (p.x[:, :4]-1.)/(4*SPOT_SCALE)
    for k, op in enumerate((np.maximum, np.minimum), 4):
        inc[:, 1::2, k] = np.diff(op.accumulate(p.v, axis=1), axis=1, prepend=V0)/VIX_SCALE
    return signature(inc, order)


def global_map(p, order):
    data = np.empty((len(p.x), 9))
    data[:, ::2], data[:, 1::2] = p.x, p.v
    return features(data, order)[:, 1:]


def state(p, forward):
    return ((1.-p.x[:, :4].mean(axis=1))/SPOT_SCALE,
            p.v.max(axis=1)/forward, p.v.min(axis=1)/forward)


def barriers(grid, forward):
    """Retain distinct, nonconstant cuts. Remove all aliases of the test cuts."""
    nodes = np.array(grid.vix)/forward
    held = [(nodes >= b) for b in LEVELS.values()]
    cuts = {}
    for value in np.arange(50, 161, 5)/100:
        above = nodes >= value
        if any(np.array_equal(above, h) for h in held):
            continue
        if above.any() and not above.all():
            cuts.setdefault(above.tobytes(), value)
    return tuple(cuts.values())


def gate_map(p, forward, cuts, mixed=True, tau=0., degree=1):
    """For each cut use both extrema. Products are shuffle sums of terminal channels."""
    d, high, low = state(p, forward)
    gates = np.column_stack([expit((v-b)/tau) if tau else (v >= b).astype(float)
                             for b in cuts for v in (high, low)])
    return np.column_stack([gates*d[:, None]**k for k in range(degree+1 if mixed else 1)])


def feature_map(name, p, forward, cuts):
    if name.startswith("global"):
        return global_map(p, int(name[-1]))
    if name.startswith("aug"):
        return augmented(p, int(name[-1]))
    d, high, low = state(p, forward)
    h, l = (high-1.)*forward/VIX_SCALE, (low-1.)*forward/VIX_SCALE
    if name == "extrema":
        return np.column_stack([h, l, h*h, h*l, l*l])
    if name == "cross":
        return np.column_stack([h, l, h*h, h*l, l*l, d*h, d*l])
    if name == "joint":
        return np.column_stack([global_map(p, 3), .5*(np.diff(p.v, axis=1)/VIX_SCALE)**2])
    if name in ("hit", "mixed", "mixed3"):
        return gate_map(p, forward, cuts, name != "hit", degree=2 if name == "mixed3" else 1)
    if name.startswith("soft"):
        return gate_map(p, forward, cuts, tau=int(name[4:])/100)
    if name in ("oracle_hit", "oracle_mix"):
        z = np.column_stack([high >= LEVELS["max"], low >= LEVELS["min"]]).astype(float)
        return z if name == "oracle_hit" else np.column_stack([z, z*d[:, None]])
    if name in ("rbf", "rbf_aug"):
        # Paired sine/cosine random Fourier features, deterministic across batches.
        raw = global_map(p, 3)/8 if name == "rbf" else np.column_stack([d, h, l])
        w = np.random.default_rng(128).normal(size=(raw.shape[1], 12))
        return np.column_stack([np.cos(raw@w), np.sin(raw@w)])/np.sqrt(12)
    raise ValueError(name)
