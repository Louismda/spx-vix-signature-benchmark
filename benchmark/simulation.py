"""Monte Carlo reference markets on four aligned 30-day windows."""

from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

WINDOWS = 4
DAYS = 30 * np.arange(1, WINDOWS + 2)
TENOR = 30 / 365
V0 = 0.20
BATCH_SIZE = 2048


@dataclass(frozen=True)
class Generator:
    name: str
    family: str
    hurst: float = 0.12
    vol_of_vol: float = 0.50
    rho: float = -0.68
    shift: float = 1 / 52
    kappa: float = 2.0
    long_variance: float = V0 ** 2


GENERATORS = (
    Generator("Heston", "heston", vol_of_vol=0.38, rho=-0.70),
    Generator("Volterra–Stein–Stein", "stein"),
    Generator("Rough Bergomi", "rbergomi", hurst=0.10, vol_of_vol=1.6, shift=0.0),
)


@dataclass(frozen=True)
class Paths:
    x: np.ndarray
    v: np.ndarray


def brownian_weights(generator, dt, count):
    # Constant coefficient on each lag interval, preserving that cell's kernel L2 mass.
    a = generator.shift + dt * np.arange(count + 1)
    exponent = 2 * generator.hurst
    if generator.family == "stein":
        if generator.shift <= 0:
            raise ValueError("The shifted fractional kernel needs a positive shift")
        log_step = np.log1p(dt / a[:-1])
        increments = (log_step if exponent == 0 else
                      a[:-1]**exponent * np.expm1(exponent*log_step) / exponent)
    else:
        if not 0 < generator.hurst < .5:
            raise ValueError("Rough Bergomi needs 0 < H < 1/2")
        increments = np.diff(a ** exponent)
    return np.sqrt(increments / dt)

def conditional_variance(generator, past, known_var, future_var):
    p = generator.vol_of_vol
    if generator.family == "rbergomi":
        return V0**2 * np.exp(p * past - .5 * p*p * known_var)
    # Eq. (1.4), with signed spot volatility and normalization by E[Y_u^2].
    return V0**2 * ((1. + p * past)**2 + p*p * future_var) / (1. + p*p * (known_var + future_var))

def simulate_volterra(generator, n_paths, seed, steps_per_day):
    """Simulate both Gaussian Volterra drivers and their 30-day VIX fixings."""
    dt = 1 / (365 * steps_per_day)
    grid = DAYS * steps_per_day
    n_steps, window = grid[-1], 30 * steps_per_day
    kernel = brownian_weights(generator, dt, n_steps)
    var = np.r_[0., dt * np.cumsum(kernel**2)]
    fft_size = next_fast_len(2 * n_steps - 1)
    kernel_fft = rfft(kernel, fft_size)
    observation_matrices = []
    for t in grid[:-1]:
        offsets = np.arange(window)
        weights = kernel[t - 1 - np.arange(t)[:, None] + offsets]
        future_var = var[offsets]
        known_var = var[t + offsets] - future_var
        observation_matrices.append((t, weights, known_var, future_var))

    rng = np.random.default_rng(seed)
    x = np.empty((n_paths, WINDOWS + 1))
    v = np.empty((n_paths, WINDOWS))
    for start in range(0, n_paths, BATCH_SIZE):
        take = slice(start, min(start + BATCH_SIZE, n_paths))
        size = take.stop - take.start
        z = rng.standard_normal((size, n_steps, 2)) * np.sqrt(dt)
        dw = z[:, :, 0]
        db = generator.rho * dw + np.sqrt(1 - generator.rho**2) * z[:, :, 1]
        g = np.column_stack((np.zeros(size), irfft(rfft(dw, fft_size) * kernel_fft, fft_size)
                             [:, :n_steps - 1]))
        left_var = var[:-1]
        if generator.family == "rbergomi":
            sigma = np.sqrt(conditional_variance(generator, g, left_var, 0.))
        else:
            p = generator.vol_of_vol
            sigma = V0 * (1. + p * g) / np.sqrt(1. + p*p * left_var)
        log_x = np.cumsum(-.5 * sigma**2 * dt + sigma * db, axis=1)
        x[take] = np.exp(log_x[:, grid - 1])
        for j, (t, weights, known, future) in enumerate(observation_matrices):
            past = dw[:, :t] @ weights
            v[take, j] = np.sqrt(conditional_variance(generator, past, known, future).mean(axis=1))
    if not (np.isfinite(x).all() and np.isfinite(v).all() and np.all(x > 0) and np.all(v > 0)):
        raise RuntimeError(f"Invalid simulated paths for {generator.name}")
    return Paths(x, v)

def simulate_heston(g,n,seed,steps_per_day):
    """Exact CIR variance endpoints and moment-compensated SPX log steps."""
    dt = 1/(365*steps_per_day)
    marks = DAYS*steps_per_day
    decay = np.exp(-g.kappa*dt)
    sq = g.vol_of_vol**2
    c = sq*(-np.expm1(-g.kappa*dt))/(4*g.kappa)
    df = 4*g.kappa*g.long_variance/sq
    a = g.rho*g.kappa/g.vol_of_vol-.5*g.rho**2
    b = g.rho/g.vol_of_vol+a*.5*dt
    # log1p retains precision when a short time step makes the factor close to one.
    correction = 2 * c * b
    if correction >= 1:
        raise ValueError("Heston compensator does not exist on this time mesh.")
    log_factor = np.log1p(-correction)
    average_decay = -np.expm1(-g.kappa*TENOR)/(g.kappa*TENOR)
    rng = np.random.default_rng(seed)
    q = np.full(n,V0**2)
    log_s = np.zeros(n)
    x,v = [],[]
    targets = set(marks)
    for i in range(1,marks[-1]+1):
        noncentrality = decay*q/c
        next_q = c*rng.noncentral_chisquare(df,noncentrality)
        integrated = .5*dt*(q+next_q)
        correlated = g.rho/g.vol_of_vol*(next_q-q-g.kappa*g.long_variance*dt+g.kappa*integrated)
        log_moment = (-g.rho/g.vol_of_vol*(q+g.kappa*g.long_variance*dt)+a*.5*dt*q
                      - .5 * df * log_factor + noncentrality * c * b / (1 - correction))
        log_s += (correlated-.5*integrated+np.sqrt((1-g.rho**2)*integrated)*rng.standard_normal(n)
                  -log_moment)
        q = next_q
        if i in targets:
            x.append(np.exp(log_s))
            if i < marks[-1]:
                v.append(np.sqrt(g.long_variance+(q-g.long_variance)*average_decay))
    return Paths(np.column_stack(x),np.column_stack(v))

def simulate(generator, n_paths, seed, steps_per_day):
    """Return SPX at days 30 to 150 and VIX at days 30 to 120."""
    if generator.family == "heston":
        return simulate_heston(generator, n_paths, seed, steps_per_day)
    return simulate_volterra(generator, n_paths, seed, steps_per_day)
