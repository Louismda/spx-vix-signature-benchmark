# SPX–VIX calibration with path signatures

[Methods](docs/methods.md) · [Notebook](Benchmark.ipynb) · [Hybrid results](docs/results.md)

How much can monthly SPX–VIX blocks tell us about a payoff spanning several months? This benchmark compares six ways to connect the same four blocks. Heston, Volterra–Stein–Stein and rough Bergomi generate independent training and test samples.

**Monthly SPX–VIX dependence.** All methods use the same synthetic training pair distributions to select monthly blocks. This requires information beyond vanilla prices. 

## Five hybrid SPX–VIX contracts

Both indices are observed on days 30, 60, 90 and 120. The options expire on day 120. Define $S_T=S_4$, $L=\min_i S_i$, $\bar S=\frac14\sum_i S_i$, $M=\max_i V_i$ and $m=\min_i V_i$. SPX starts at one and VIX is a decimal with $V_0=0.20$.

| Contract | Payoff per unit of SPX notional | Variable |
|---|---|---|
| Asian put | $(K-\bar S)^+\mathbf{1}_{\{M>B\}}$ | High barrier |
| Lookback put | $(K-L)^+\mathbf{1}_{\{M>B\}}$ | High barrier |
| Weighted SPX put | $(K-S_T)^+M/V_0$ | SPX strike |
| SPX call | $(S_T-K)^+\mathbf{1}_{\{m>B\}}$ | Low barrier |
| Double lookback | $(K-L)^+(M-B)^+$ | High barrier |

Prices are in basis points of SPX notional. The weighted put varies $K$ from 0.90 to 1.10. All other contracts use $K=1$. The barrier $B$ equals the level times the mean of the four training VIX forwards. High levels range from 1.0 to 1.4 and low levels from 0.7 to 1.1. All triggers are strict. For the double lookback, a VIX excess of six points contributes a factor of 0.06.

See [hybrid prices and bounds](docs/results.md) for both runs. The [hybrid tables](example/hybrid/) contain the current results. Other files in `example/` cover the earlier products.

## Run the benchmark

Use Python 3.11 or later from the repository root.

~~~sh
python -m pip install -e ".[notebook]"
python -m unittest discover -s tests
python -m benchmark --mode quick --bounds all --output results
python -m benchmark --mode research --bounds all --output research
python -m benchmark --mode precise --bounds selected --output precise
~~~

The notebook runs a fresh quick benchmark. Set `MODE = "precise"` for the finest preset. Use `--bounds selected` for one level per product, `all` for all levels or `off` for prices only.

| Setting | Training paths | Test paths | Steps per day | VIX nodes per fixing |
|---|---:|---:|---:|---:|
| Quick | 25,000 | 55,000 | 1 | 3 |
| Research | 100,000 | 200,000 | 2 | 4 |
| Precise | 200,000 | 400,000 | 4 | 5 |

## Check numerical accuracy

Read `precision.csv` alongside `prices.csv`. The control uses the average of four normalized SPX observations minus one, which has mean zero under the simulated martingale. Its regression coefficient is estimated on training paths. Compare `adjusted_se` with `raw_se` to check variance reduction for each payoff. The charts retain raw prices.

`grid_minus_raw` measures the average change when the same test paths are rounded to the calibration grid. `paired_se` measures uncertainty in that difference. These errors are conditional on training. They exclude time discretization and calibration uncertainty. The precise preset refines time and VIX while keeping the SPX grid fixed. More VIX nodes increase the size of the history LP.

## Implementation

| Module | Role |
|---|---|
| [simulation.py](benchmark/simulation.py) | Three reference laws and conditional VIX fixings |
| [market.py](benchmark/market.py) | Vanilla panel, grids and two linear programs for monthly blocks |
| [signature.py](benchmark/signature.py) | Two-channel signed area and localized VIX moments |
| [priors.py](benchmark/priors.py) | Full signatures of time, log SPX and VIX, order-3 ridge regression |
| [laws.py](benchmark/laws.py) | History flows, stitching, moment calibration and Sinkhorn projections |
| [bounds.py](benchmark/bounds.py) | Exact recombination of equivalent histories for each payoff |
| [payoffs.py](benchmark/payoffs.py) | Five hybrid SPX–VIX payoffs |
| [precision.py](benchmark/precision.py) | Control variate and paired grid errors |
| [experiment.py](benchmark/experiment.py) | Price bounds, dual checks and comparisons |
| [report.py](benchmark/report.py) | Figures and error tables |
