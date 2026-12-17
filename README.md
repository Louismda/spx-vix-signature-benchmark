# SPX–VIX calibration with path signatures

[Mathematics (PDF)](docs/mathematics.pdf) · [LaTeX source](docs/mathematics.tex) · [Notebook](Benchmark.ipynb) · [Results and bounds](docs/results.md)

How much can monthly SPX–VIX blocks tell us about a payoff spanning several months? This benchmark compares nine ways to connect the same four blocks. Heston, Volterra–Stein–Stein and rough Bergomi generate independent training and test samples.

**The payoff matters.** In the research run, adding a squared VIX spread quote from the calendar's own window to the earlier quote reduces the zero-strike calendar interval by 74–78% relative to the original blocks. The same two quotes reduce interval widths by at most 1.11% at the two representative Asian barriers.

![Research calendar prices, learned priors and bounds](example/research_vix_calendar_3_4.png)

The first row compares stitching, moment projection and transfer, previous VIX and signed area. The second row compares linear signature means at orders 2–4 and order-4 softmax. These learned priors observe joint training histories including the 3–4 transition. Transfer uses only a 2–3 dependence quote. The third row gives the feasible price intervals for each set of exact constraints. All intervals condition on the selected blocks and next-SPX kernels.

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
| [priors.py](benchmark/priors.py) | Full signatures of time, log SPX and VIX, ridge and softmax fits |
| [laws.py](benchmark/laws.py) | History flows, stitching, moment calibration and Sinkhorn projections |
| [bounds.py](benchmark/bounds.py) | Exact recombination of equivalent histories for each payoff |
| [payoffs.py](benchmark/payoffs.py) | Calendar and two Asian puts |
| [experiment.py](benchmark/experiment.py) | Price bounds, dual checks and comparisons |
| [report.py](benchmark/report.py) | Figures and error tables |
