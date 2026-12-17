# SPX–VIX calibration with path signatures

A reproducible comparison of Guyon-style Markovian stitching, level-two signature moment constraints, and level-two signature transition states. Heston, rough Bergomi, and Volterra–Stein–Stein generate three synthetic markets. The common blocks use synthetic option quotes, VIX bin masses and one VIX dependence quote. Independent Monte Carlo paths provide the reference values for the VIX calendar 3–4 and two VIX-triggered SPX Asian puts.

[Open the benchmark notebook](Benchmark.ipynb) · [Read the methods and definitions](docs/methods.md) · [See the results](docs/results.md) · [Browse example outputs](example/)

![Held-out VIX calendar prices under three reference models](example/vix_calendar_3_4.png)

## Full signature priors

The benchmark also fits Gaussian priors with linear signature means at orders 2, 3 and 4 and a categorical softmax prior at order 4. These methods have **additional training information**. They learn from simulated joint histories, including the 3–4 transition. Independent paths are reserved for test prices. The original methods and their figures above remain available as baselines.

[Quick-run pricing errors for all methods](example/full_signature_errors.csv) · [Research-run errors](example/research_full_signature_errors.csv) · [Construction and interpretation](docs/full_signatures.md)

## Reproduce the benchmark

Requires Python 3.11 or later. Run these commands from the repository root.

~~~text
python -m pip install -e ".[notebook]"
python -m benchmark --mode quick --bounds all --output results
python -m unittest discover -s tests
~~~

Open `Benchmark.ipynb` to read the bundled figures and tables. Its first code cell can switch to running the experiment locally. The research setting uses a finer time mesh, an additional VIX node per fixing, and more Monte Carlo paths. The selected-bounds setting solves one strike or barrier per product. The quick example computes bounds at all displayed levels.

## What the experiment measures

- **Common calibration.** Fit overlapping 30-day SPX–VIX blocks by linear optimal transport. The exact conditional martingale and log-contract identities apply at every active state. SPX vanilla residuals and VIX price residuals from binning are reported in market units.
- **Moment constraint.** Match the synthetic squared VIX 2–3 spread, which is twice the second-level signature of that one-dimensional subpath in VIX points. Compare the minimum-entropy law using this moment alone and a separate forecast that transfers its fitted multiplier to other dates. Linear optimization gives price bounds with the moment imposed directly on admissible laws.
- **Signature as state.** Use current SPX, the preceding VIX and a quantised level-two signed area in the transition kernel. Compare it with the preceding-VIX control and with its own Markovization. Since every law preserves the common blocks, its own Markovization is exactly Guyon stitching in this experiment.
- **Admissible laws.** Report feasibility and affine dimension. Positive dimension means there are uncountably many laws. A single independent interior equality reduces dimension by one. Counting the discrete paths would count the support of a law.
- **Out-of-sample pricing.** Report held-out prices, errors against raw and gridded Monte Carlo, Asian trigger frequencies and conditional put values. The finite-grid bounds pertain to the stated fixed-block universe. The raw reference also reflects grid approximation error.

## Code map

| File | Responsibility |
| --- | --- |
| [simulation.py](benchmark/simulation.py) | Three reference models and conditional 30-day VIX calculations |
| [market.py](benchmark/market.py) | Grids, quote construction and common block calibration |
| [signature.py](benchmark/signature.py) | Level-two tensor and pre-fixing area update |
| [laws.py](benchmark/laws.py) | Path flows, stitching, moment projection and signature-state projection |
| [payoffs.py](benchmark/payoffs.py) | Definitions and units of the three exotics |
| [experiment.py](benchmark/experiment.py) | Benchmark, validation and price-bound optimization |
| [report.py](benchmark/report.py) | Figures, pricing errors and memory decomposition |

The [full tensor implementation](benchmark/priors.py) exports coefficients by fixing and tensor word in `signature_coefficients.csv`.
