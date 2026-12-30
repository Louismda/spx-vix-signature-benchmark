# SPX–VIX calibration with path signatures

[Methods](docs/methods.md) · [Notebook](Benchmark.ipynb) · [Results and bounds](docs/results.md)

How much can monthly SPX–VIX blocks tell us about a payoff spanning several months? This benchmark compares six ways to connect the same four blocks. Heston, Volterra–Stein–Stein and rough Bergomi generate independent training and test samples.

**Monthly SPX–VIX dependence.** All methods use the same synthetic training pair distributions to select monthly blocks. This requires information beyond vanilla prices. For the Heston minimum-trigger Asian put at 0.90 in research mode, the Signature prior gives 175.03 bp against 194.28 bp on the test grid. The fixed-block interval is [90.63, 235.03] bp. [Inspect the fitted correlations](example/research_pairs.csv).

![Research calendar prices, Signature prior and bounds](example/research_vix_calendar_3_4.png)

The first row compares stitching, moment projection and transfer, previous VIX and signed area. The second row shows the **Signature prior** in blue diamonds. It uses linear regression on the order-3 signature and observes joint training histories including the 3–4 transition. Transfer fits its multiplier to the 2–3 spread quote. The third row gives the feasible price intervals for each set of exact constraints. All intervals condition on the selected blocks and next-SPX kernels.

[Maximum-trigger Asian put](example/research_asian_put_vix_maximum.png) · [Minimum-trigger Asian put](example/research_asian_put_vix_minimum.png) · [Research bounds](example/research_bounds.csv) · [All outputs](example/)

## Five contracts

All contracts observe VIX on days 30, 60, 90 and 120. Write $V_i$ in decimals. The two fixed-strike lookbacks pay in VIX points.

| Contract | Payoff | Strikes (points) |
|---|---|---|
| Maximum call | $(100\max_i V_i-K)^+$ | 16, 20, 24, 28, 32 |
| Minimum put | $(K-100\min_i V_i)^+$ | 8, 12, 16, 20, 24 |

The calendar call uses the last two fixings. The two Asian puts use a VIX maximum or minimum as a trigger and pay in basis points of SPX notional. The archived [results](example/) cover these original three products. Run the notebook or CLI to generate all five.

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
| [payoffs.py](benchmark/payoffs.py) | Calendar, two Asian puts and two VIX lookbacks |
| [precision.py](benchmark/precision.py) | Control variate and paired grid errors |
| [experiment.py](benchmark/experiment.py) | Price bounds, dual checks and comparisons |
| [report.py](benchmark/report.py) | Figures and error tables |
