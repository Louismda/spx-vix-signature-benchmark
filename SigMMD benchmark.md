# Expected signatures and SPX–VIX price bounds

[Methods](docs/methods.md) · [Signature prior](docs/full_signatures.md) · [Quick tables](example/sigmmd/quick) · [Research tables](example/sigmmd/research)

How much can expected path signature information tighten martingale optimal transport bounds for joint SPX–VIX exotic derivatives?

**The payoff matters.** Across the 48 quick market–contract pairs, the combined signature restriction removes 60.7% of the fixed-block width on average for the VIX calendar, 2.7% for the maximum-trigger Asian put and 2.8% for the minimum-trigger put. Most of the calendar result can be obtained from a single second moment on the priced window. Earlier local moments alone remove zero calendar width. These are conditional identification intervals under synthetic information. The choice of radius matters.

![Research intervals and independent Monte Carlo prices](example/sigmmd/intervals.png)

Each row uses one simulated market. Gray bars fix the monthly blocks, then add the exact 2–3 squared spread. Green adds the 3–4 quote as well. Blue starts again from the fixed blocks and adds a ball around the empirical expected signature. The diamond is one feasible price in that ball. The dashed and dotted lines use the same independent test paths, on and off the grid.

## Information and contracts

The [monthly fit](docs/methods.md) uses synthetic vanilla quotes and training pair frequencies. It fixes the law of each triple $(S_i,V_i,S_{i+1})$ and the kernel for the next SPX conditional on current SPX and VIX. Each active row has zero expected SPX increment and conditional expected annualized log variance equal to $V_i^2$. The remaining choice couples the incoming history to the current VIX at each spot. All intervals below condition on these blocks and kernels. Allowing them to move would define a different transport problem.

The calendar pays $(100(V_4-V_3)-K)^+$ in VIX points. The Asian puts pay $10^4(1-\sum_{i=1}^4 S_i/4)^+$ bp when the maximum or minimum of the four VIX fixings reaches the stated multiple of the mean training VIX forward. The minimum trigger requires all four fixings to reach the barrier. Spot starts at one, rates are zero and VIX is in decimals.

Training and test paths are independent draws from the same generator. The grid, blocks, moment targets, signature means, barriers and radii use training data alone. The calendar transition 3–4 **is observed in training**, including in the full-path signature. This measures the value of extra information beyond vanilla options. It does not test prediction of an unseen transition. Neither the test payoffs nor the training exotic prices enter the signature constraints.

## Expected signature restrictions

Use the [prior interpolation](docs/full_signatures.md) through the last SPX observation $S_5$. From $(0,1,0.20)$ in market units, advance time by one month and log SPX by $\Delta\log S/0.15$ together, then advance VIX by $\Delta V/0.10$ on its own axis. There are five spot moves and four VIX updates. The global feature $G$ stacks all 39 nonconstant signature coordinates through order three. The three local features are

$$L_i=\tfrac12((V_{i+1}-V_i)/0.10)^2,\qquad i=1,2,3.$$

Each is the VV word of a one-dimensional subpath. Write $q_{i,i+1}=200\,\mathbb E[L_i]$ in VIX points squared. The experiments use $G$, $L$, or their direct sum $(G,L)$ without further weighting. A fourth experiment adds the exact 2–3 quote to the combined specification. No mean or scale is estimated from test paths.

For feature vector $\phi$, use $k(p,p')=\langle\phi(p),\phi(p')\rangle$. Let $x$ contain history flows and let $F$ map them to feature means. Each row of $F$ is the [linear payoff operator](benchmark/laws.py) applied to one feature. The empirical target $\hat\mu$ averages the same features on gridded training paths. The finite signature MMD is

$$d(x)=\|Fx-\hat\mu\|_2.$$

This is the norm of the difference of empirical means, equivalently the biased kernel MMD estimator before squaring. A finite linear kernel can give distance zero for distinct laws. We use it as an information constraint, with no hypothesis test or p-value. See [Alden, Horvath and Issa](https://arxiv.org/abs/2506.01718) for signature two-sample tests.

### Feasibility and choice of radius

Let $\mathcal M=\{x\ge0:Ax=b\}$ encode conservation and block masses, optionally including $q_{23}$. Compute $d_*=\min_{x\in\mathcal M}d(x)$. The reference $x_0$ is stitching, or the moment-only law if the exact 2–3 quote is required. Set

$$\varepsilon_\alpha=d_*+\alpha(d(x_0)-d_*).$$

The main comparison uses $\alpha=0.01$. This leaves 1% of the distance gap above the best feasible fit. It is a tight sensitivity scenario, without a statistical coverage interpretation. At 100% the reference becomes feasible but some other laws can still be excluded. Different kernels have different floors and reference gaps. Their balls need not be nested at equal fractions.

For a payoff with flow coefficients $c$, solve two second-order cone programs

$$\left[\min_{x\in\mathcal M,\ d(x)\le\varepsilon_\alpha}c^\top x,\quad
\max_{x\in\mathcal M,\ d(x)\le\varepsilon_\alpha}c^\top x\right].$$

Each endpoint can use a different law. For a common point law across all payoffs minimize $\frac12\|x-x_0\|_2^2$ in the same ball. This strictly convex tie-break is in flow coordinates and depends on the chosen grid and parameterization. It avoids quoting prices from an arbitrary minimizer of a low-rank loss. It is distinct from the existing regression and Sinkhorn Signature prior.

### Which coordinates move?

The [solver](benchmark/sigmmd.py) subtracts a reference VIX choice at every history and transfers its value to the parent through the fixed SPX kernel. It then subtracts a spot–VIX term of known expectation. Iterating backwards gives a matrix $D$ such that $F(x-x_0)=D(x-x_0)$ on feasible flows. A thin SVD separates the range of $D$ from the fixed orthogonal residual. The squared norm is the sum of both squared components. Dropping the fixed component from the reported distance would change the radius convention.

In these grids the first 12 global coordinates through degree two have rank zero after elimination. A ball on these words either leaves the entire feasible set or excludes it. The global order-three map has six moving directions, the local map three and the combined map nine before imposing a quote. Exact matching of the global empirical mean is infeasible. Rounding and the fitted block restrictions already force a nonzero discrepancy. The gap between the fixed residual and the attainable minimum also reflects positivity constraints.

## Quick comparison

![All quick strikes and thresholds](example/sigmmd/prices.png)

Lines join discrete contracts. The shaded intervals are optimized separately at each level. The [summary](example/sigmmd/quick/summary.csv) averages $100(1-W_\alpha/W_0)$ across contracts, giving each generator and each level equal weight within a family. $W_0$ is fixed-block width except in the last row, which uses the exact 2–3 baseline. Widths below numerical resolution are excluded from percentage averages.

| Information | Calendar (18) | Maximum (15) | Minimum (15) |
|---|---:|---:|---:|
| Global through order 2, feasible radius | 0% | 0% | 0% |
| Global through order 3 | 17.15% | 2.27% | 1.41% |
| Local VV only | 78.21% | 0.61% | 2.98% |
| Combined | 60.69% | 2.66% | 2.78% |
| Combined after exact 2–3 | 60.99% | 2.67% | 2.61% |

The combined ball includes 18/18, 15/15 and 14/15 gridded test means respectively. Against raw test means the counts are 18/18, 12/15 and 11/15. Local VV alone includes only 15/18 raw calendar means. A narrow interval can leave out the raw price because the grid changes the payoff distribution. The test law need not satisfy the fitted blocks even on the grid.

### Point price errors

Mean absolute error across the same quick contracts, shown as grid / raw. Calendar errors are VIX points and Asian errors are bp. [Full table](example/sigmmd/quick/errors.csv).

| Law | Calendar | Maximum | Minimum |
|---|---:|---:|---:|
| Stitching | 0.923 / 0.973 | 10.53 / 19.03 | 39.24 / 63.00 |
| Moment only | 0.923 / 0.973 | 7.53 / 18.03 | 34.15 / 58.43 |
| Signature prior | 0.054 / 0.148 | 15.62 / 21.59 | 18.70 / 41.46 |
| Global | 0.108 / 0.199 | 11.91 / 19.13 | 28.77 / 52.45 |
| Local | 0.042 / 0.158 | 11.84 / 21.51 | 23.17 / 42.67 |
| Combined | 0.036 / 0.161 | 16.89 / 22.27 | 24.59 / 47.23 |
| Combined after exact 2–3 | 0.038 / 0.162 | 17.99 / 22.70 | 23.42 / 46.31 |

The combined point is closest on the gridded calendar. The Signature prior is closer on the raw calendar and both minimum-trigger comparisons. Moment only gives the lowest maximum-trigger error here. A tighter interval does not imply a better point estimate.

## Research prices and bounds

The larger run uses the repository's [three selected levels](example/sigmmd/research/selected.csv). Each market uses its own freshly calibrated blocks. The last two columns give the combined point law and the reduction relative to the fixed-block interval. All nine combined intervals contain both test means. The quick and research runs change simulation size, time discretization and grid together. They are not a controlled convergence study.

| Contract | Market | Grid MC | Raw MC | Blocks | Combined | Point | Reduction |
|---|---|---:|---:|---:|---:|---:|---:|
| Calendar 0 | Heston | 1.611 | 1.745 | 0.639–3.922 | 0.680–2.404 | 1.523 | 47.48% |
| | Volterra–Stein–Stein | 1.937 | 2.099 | 0.525–4.725 | 0.829–2.938 | 1.966 | 49.78% |
| | Rough Bergomi | 1.991 | 2.191 | 0.399–4.458 | 0.903–2.985 | 2.078 | 48.71% |
| Maximum 1.20 | Heston | 245.74 | 263.51 | 171.48–290.42 | 171.65–287.58 | 221.21 | 2.52% |
| | Volterra–Stein–Stein | 246.04 | 273.15 | 158.84–290.36 | 158.92–289.98 | 225.76 | 0.36% |
| | Rough Bergomi | 235.04 | 249.65 | 146.82–278.85 | 146.90–277.63 | 211.78 | 0.98% |
| Minimum 0.90 | Heston | 194.28 | 223.70 | 90.63–235.03 | 92.92–232.72 | 180.74 | 3.19% |
| | Volterra–Stein–Stein | 184.74 | 208.51 | 97.35–240.74 | 97.35–239.96 | 184.64 | 0.54% |
| | Rough Bergomi | 144.56 | 168.31 | 38.71–171.56 | 41.74–171.56 | 117.84 | 2.28% |

For the Heston minimum trigger the interval loses only 4.60 bp of width. The combined point moves from stitching at 148.31 to 180.74 bp. The Signature prior gives 175.03 bp. The raw and gridded test prices differ by 29.42 bp, compared with Monte Carlo standard errors of 1.06 and 0.95 bp. The choice of reference matters more than the change in width in this example.

### Is the calendar gain a consequence of observing 3–4?

The [research averages](example/sigmmd/research/summary.csv) at strike zero are 14.43% for the global kernel, 65.48% for the local kernel and 48.66% for the combined kernel. An [independent LP](benchmark/calendar_control.py) explains the entire local result.

At each $S_4$ the third block fixes $(V_3,S_4)$ and the fourth fixes $(S_4,V_4)$. Couple these two margins freely. Any resulting conditional law of $V_4$ given $(V_3,S_4)$ extends an admissible earlier history by ignoring its other coordinates and keeping the last SPX kernel. Conversely every admissible history law induces such a coupling. The earlier VV targets are jointly attainable here. They can therefore be matched without consuming any of the local radius needed for the calendar.

It follows that the local ball gives exactly the same calendar bounds as

$$\left|\mathbb E[(100(V_4-V_3))^2]-\hat q_{34}\right|\le 200\varepsilon_\alpha.$$

Removing the 3–4 coordinate leaves the fixed-block calendar interval unchanged. Setting the band to zero reproduces the exact two-quote interval. The [quick](example/sigmmd/quick/calendar_control.csv) and [research](example/sigmmd/research/calendar_control.csv) LPs check all three statements. The argument does not apply to a trigger depending on the entire history. Global words also involve the last transition and do not provide a clean holdout.

The local target can be matched exactly, while the combined distance has a positive floor. For Heston research the local radius is about 0.00218. The combined minimum is 0.37599 and the radius 0.37864. A shared norm budget around a nonzero floor can allow substantially more variation in individual VV words. Adding coordinates and resetting the radius can widen a particular interval.

## Sensitivity to the distance budget

![Width reductions as the radius increases](example/sigmmd/sensitivity.png)

Solid lines show research, dashed lines quick, at the same three selected levels. The horizontal axis is logarithmic. Each column below averages over the three research markets.

| Fraction of gap | Calendar 0 | Maximum 1.20 | Minimum 0.90 |
|---:|---:|---:|---:|
| 0.1% | 62.02% | 12.84% | 10.21% |
| 1% | 48.66% | 1.29% | 2.00% |
| 5% | 31.00% | 0.17% | 0.10% |
| 25% | 9.59% | 0.00% | 0.00% |
| 100% | 0.00% | 0.00% | 0.00% |

For the Asian puts most of the effect disappears between 0.1% and 5%. Low-order means leave considerable freedom in how trigger events coincide with a low average spot. Matching these means very closely can force a particular dependence pattern because the training target lies outside the feasible set. A near-minimum radius should therefore be treated as a stress scenario. One seed per setting gives no estimate of the sampling variability of the reduction.

## Numerical checks and reproduction

The two modes produced 300 signature intervals and 24 point laws. Of 648 Clarabel solves, 622 returned `Solved` and 26 returned `AlmostSolved`. Both statuses must pass the same checks. Maximum absolute equality residual was below 2.7e-10, negativity below 1.1e-11 and cone excess below 4.1e-11. The maximum absolute primal–dual objective gap in solver units was below 1.2e-10. Endpoint objectives are divided by the greater of one and the largest absolute payoff coefficient. The largest difference between the full and reduced feature distances was below 5.4e-9. All 21 last-step comparisons agreed within 1e-8 VIX points. These are numerical checks, not exact certificates.

The run also checks nesting across radii, containment in the appropriate LP interval, point containment at the main and looser radii, and reconstruction of monthly blocks from point laws. Tiny negative width reductions in the CSVs are floating-point noise. LP baselines are recomputed in the same run because different optimal monthly fits can arise across solver versions.

Use Python 3.11 or later at the repository root. The stored run used Python 3.12, NumPy 2.3.5, SciPy 1.16.3, pandas 3.0.1, Clarabel 0.11.1 and Matplotlib 3.11.2. Seed 94732 is split by market, then by training and test. Quick uses 25,000 / 55,000 paths, one step per day and three VIX nodes. Research uses 100,000 / 200,000 paths, two steps per day and four VIX nodes.

~~~sh
python -m pip install -e ".[sigmmd]"
python -m unittest discover -s tests
python -m benchmark.signature_bounds --mode quick
python -m benchmark.signature_bounds --mode research
python -m benchmark.calendar_control
python -m benchmark.sigmmd_report
~~~

Both modes write under [example/sigmmd](example/sigmmd). Use the same `--output` directory for all four commands to keep a separate run. The bounds command also accepts `--market 0`, `1` or `2` for Heston, Volterra–Stein–Stein or rough Bergomi respectively. Complete both modes before generating figures.

| File in each market folder | Contents |
|---|---|
| prices.csv | LP intervals, point prices and independent MC means with standard errors |
| bounds.csv | Kernel, radius, reference interval, endpoints, width and percentage reduction |
| diagnostics.csv | Feature rank before optional quote, attainable floor, reference and test distances, moments and block residual |
| coordinates.csv | Training, independent test and fitted means by word |
| checks.csv | Status and residuals for each conic or quadratic solve |

[Quick selected levels](example/sigmmd/quick/selected.csv) · [Research selected levels](example/sigmmd/research/selected.csv) · [Research errors](example/sigmmd/research/errors.csv) · [History flow formulation](benchmark/signature_bounds.py) · [Analytic tests](tests/test_sigmmd.py)
