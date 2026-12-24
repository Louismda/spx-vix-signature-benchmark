# SPX–VIX calibration with path signatures

[Methods](docs/methods.md) · [Notebook](Benchmark.ipynb) · [Results and bounds](docs/results.md) · [SigMMD benchmark](SigMMD%20benchmark.md) · [Payoff-aware Signature MOT Bounds](Payoff-aware%20Signature%20MOT%20Bounds.md)

How much can monthly SPX–VIX blocks tell us about a payoff spanning several months? This benchmark compares six ways to connect the same four blocks. Heston, Volterra–Stein–Stein and rough Bergomi generate independent training and test samples.

**Monthly SPX–VIX dependence.** All methods use the same synthetic training pair distributions to select monthly blocks. This requires information beyond vanilla prices. For the Heston minimum-trigger Asian put at 0.90 in research mode, the Signature prior gives 175.03 bp against 194.28 bp on the test grid. The fixed-block interval is [90.63, 235.03] bp. [Inspect the fitted correlations](example/research_pairs.csv).

![Research calendar prices, Signature prior and bounds](example/research_vix_calendar_3_4.png)

The first row compares stitching, moment projection and transfer, previous VIX and signed area. The second row shows the **Signature prior** in blue diamonds. It uses linear regression on the order-3 signature and observes joint training histories including the 3–4 transition. Transfer fits its multiplier to the 2–3 spread quote. The third row gives the feasible price intervals for each set of exact constraints. All intervals condition on the selected blocks and next-SPX kernels.

[Maximum-trigger Asian put](example/research_asian_put_vix_maximum.png) · [Minimum-trigger Asian put](example/research_asian_put_vix_minimum.png) · [Research bounds](example/research_bounds.csv) · [All outputs](example/)

## Reproduce the results

Use Python 3.11 or later from the repository root.

~~~sh
python -m pip install -e ".[notebook]"
python -m unittest discover -s tests
python -m benchmark --mode quick --bounds all --output results
python -m benchmark --mode research --bounds all --output research
~~~

Open the notebook and set `MODE` to `"quick"` or `"research"` to read either bundled run. Set `RECOMPUTE = True` to regenerate outputs. The CLI accepts `--bounds selected` for one level per payoff or `--bounds off` for point prices only.

| Setting | Training paths | Test paths | Steps per day | VIX nodes per fixing |
|---|---:|---:|---:|---:|
| Quick | 25,000 | 55,000 | 1 | 3 |
| Research | 100,000 | 200,000 | 2 | 4 |

## Implementation

| Module | Role |
|---|---|
| [simulation.py](benchmark/simulation.py) | Three reference laws and conditional VIX fixings |
| [market.py](benchmark/market.py) | Vanilla panel, grids and two linear programs for monthly blocks |
| [signature.py](benchmark/signature.py) | Two-channel signed area and localized VIX moments |
| [priors.py](benchmark/priors.py) | Full signatures of time, log SPX and VIX, order-3 ridge regression |
| [laws.py](benchmark/laws.py) | History flows, stitching, moment calibration and Sinkhorn projections |
| [bounds.py](benchmark/bounds.py) | Exact recombination of equivalent histories for each payoff |
| [payoffs.py](benchmark/payoffs.py) | Calendar and two Asian puts |
| [experiment.py](benchmark/experiment.py) | Price bounds, dual checks and comparisons |
| [report.py](benchmark/report.py) | Figures and error tables |
