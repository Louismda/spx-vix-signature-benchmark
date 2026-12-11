"""Degree-two signatures of the observed SPX–VIX axis path."""

import numpy as np

from .simulation import V0

SPOT_SCALE = .15
VIX_SCALE = .10
AREA_NODES = np.linspace(-4., 4., 33)
WORDS = ("SS", "SV", "VS", "VV")


def advance_area(spot, last_vix, area, vix, next_spot):
    """Update the antisymmetric degree-two coordinate with Chen's identity."""
    sv = (spot-1.)/SPOT_SCALE * (vix-last_vix)/VIX_SCALE
    vs = (vix-V0)/VIX_SCALE * (next_spot-spot)/SPOT_SCALE
    return area + .5*(sv-vs)


def tensor(paths):
    """Return all four degree-two entries, without quantising the area."""
    previous_vix = V0
    area = np.zeros(len(paths.x))
    for j in range(paths.v.shape[1]):
        vix = paths.v[:, j]
        area = advance_area(paths.x[:, j], previous_vix, area, vix, paths.x[:, j+1])
        previous_vix = vix
    s = (paths.x[:, -1]-1.)/SPOT_SCALE
    v = (paths.v[:, -1]-V0)/VIX_SCALE
    return np.column_stack((.5*s*s, .5*s*v+area, .5*s*v-area, .5*v*v))


def vix_increment_squared(previous, current):
    """Twice the VV signature entry of the one-coordinate subpath, in points squared."""
    return (100.*(current-previous))**2


def quantise(area):
    step = AREA_NODES[1]-AREA_NODES[0]
    index = np.rint((area-AREA_NODES[0])/step).astype(int)
    return AREA_NODES[np.clip(index, 0, len(AREA_NODES)-1)]
