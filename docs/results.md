# Results

The benchmark holds the calibrated monthly SPX–VIX blocks and conditional SPX kernels fixed. Exotic prices are compared with independent Monte Carlo from three synthetic markets. **The main finding is payoff-specific.** Transferring dependence fitted on VIX fixings 2–3 improves the next VIX calendar substantially. For the Asian puts, the same transfer makes the maximum-trigger put less accurate and makes the minimum-trigger put more accurate, with substantial errors remaining.

## Held-out VIX calendar

The calendar pays $\max(V_4-V_3-K,0)$, where the fixings and strike are expressed in VIX points. The **moment-only** method matches the squared VIX 2–3 spread and keeps the stitched transition at 3–4. Since the distribution of VIX fixing 3 and SPX at the fourth fixing is fixed by the third block, this leaves the joint distribution of VIX fixings 3 and 4 unchanged under moment-only. Its calendar curve therefore overlaps stitching. **Moment + transfer** reuses the fitted 2–3 multiplier at the next seam and changes that joint distribution. Only the 2–3 dependence quote enters this forecast.

![Held-out VIX 3–4 calendar prices across six strikes under Heston, Volterra–Stein–Stein and rough Bergomi](../example/vix_calendar_3_4.png)

The figure uses the quick run. **Monte Carlo** shows the direct simulated prices. **Monte Carlo on grid** uses the same simulated paths mapped to the calibration grid, so the gap between the two curves measures the effect of this mapping. The table gives mean absolute pricing errors across the six strikes against raw Monte Carlo, in VIX points.

| Reference model | Quick stitching | Quick moment + transfer | Research stitching | Research moment + transfer |
| --- | ---: | ---: | ---: | ---: |
| Heston | 1.579 | 0.135 | 1.696 | 0.082 |
| Volterra–Stein–Stein | 1.745 | 0.171 | 1.937 | 0.151 |
| Rough Bergomi | 1.437 | 0.117 | 1.716 | 0.410 |

The transfer improves the calendar in all three markets in both settings. The rough Bergomi error increases from 0.117 to 0.410 as the numerical settings change, so the size of the gain is sensitive to the setup. The two runs use the same seed with different sample sizes, time meshes and VIX grids. [Quick price errors](../example/price_errors.csv) · [Research price errors](../example/research_price_errors.csv)

## SPX Asian puts with VIX triggers

Both contracts use the same at-the-money put on the arithmetic average of the four SPX fixings. The **maximum trigger** requires at least one of the four VIX fixings to reach the barrier. The **minimum trigger** requires all four fixings to reach it. The horizontal axis divides the barrier by the average VIX forward.

### Maximum trigger

![SPX Asian put prices across VIX maximum barriers for the three synthetic reference markets](../example/asian_put_vix_maximum.png)

### Minimum trigger

![SPX Asian put prices across VIX minimum barriers for the three synthetic reference markets](../example/asian_put_vix_minimum.png)

The figures use the quick run. The two tables below report mean absolute errors across the five displayed barriers and actual prices at two representative barriers. All figures in these tables are basis points of SPX notional.

| Trigger | Reference model | Quick stitching MAE | Quick moment + transfer MAE | Research stitching MAE | Research moment + transfer MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| Maximum | Heston | 32.88 | 72.88 | 44.95 | 104.98 |
| Maximum | Volterra–Stein–Stein | 36.66 | 84.16 | 32.40 | 74.06 |
| Maximum | Rough Bergomi | 21.99 | 67.32 | 20.07 | 49.01 |
| Minimum | Heston | 167.23 | 122.20 | 161.67 | 118.35 |
| Minimum | Volterra–Stein–Stein | 164.48 | 123.49 | 154.53 | 113.58 |
| Minimum | Rough Bergomi | 132.77 | 106.41 | 113.41 | 90.30 |

| Trigger and barrier ratio | Reference model | Stitching | Level-2 state | Moment + transfer | Raw MC | Gridded MC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Maximum, 1.20 | Heston | 251.68 | 232.34 | 193.28 | 263.19 | 266.45 |
| Maximum, 1.20 | Volterra–Stein–Stein | 229.33 | 202.63 | 176.36 | 273.03 | 263.34 |
| Maximum, 1.20 | Rough Bergomi | 229.84 | 203.58 | 183.70 | 250.30 | 250.79 |
| Minimum, 0.90 | Heston | 65.71 | 82.29 | 122.89 | 223.73 | 228.56 |
| Minimum, 0.90 | Volterra–Stein–Stein | 58.18 | 79.73 | 107.59 | 207.61 | 218.44 |
| Minimum, 0.90 | Rough Bergomi | 30.09 | 42.45 | 57.99 | 170.98 | 147.33 |

The maximum-trigger put becomes less accurate after transfer in every market in both numerical settings. The minimum-trigger put improves in every market, yet the quick-run mean absolute errors still range from 106 to 123 bp. The same direction of change appears against the gridded reference. At the representative minimum barrier, **even the gridded Monte Carlo prices lie above the upper bounds with fixed blocks and SPX kernels**. Changing VIX dependence alone cannot recover those prices within this particular feasible set. The price gap can reflect differences in the monthly blocks, the conditional SPX kernels, or both. [Prices at every barrier](../example/prices.csv) · [Quick errors against both references](../example/price_errors.csv) · [Research errors against both references](../example/research_price_errors.csv)

### What changes the Asian price at fixed blocks?

Markovizing the signature-state law means keeping its exact monthly blocks and reconnecting them through current SPX alone. Its own Markovization is thus the common stitched law. Each Asian price is the trigger probability times the expected put payoff conditional on triggering. The trigger and conditional payoff contributions below add to the change from stitching to the level-two state. The final column compares the level-two state directly with the previous-VIX-only state, isolating the incremental effect of signed area under the chosen prior.

| Trigger and barrier ratio | Reference model | Trigger probability, stitching → state | Trigger effect (bp) | Conditional payoff effect (bp) | Total state effect (bp) | Beyond previous VIX (bp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Maximum, 1.20 | Heston | 80.3% → 73.8% | −20.34 | +1.00 | −19.34 | −3.16 |
| Maximum, 1.20 | Volterra–Stein–Stein | 80.3% → 71.3% | −25.48 | −1.22 | −26.70 | −5.65 |
| Maximum, 1.20 | Rough Bergomi | 80.4% → 71.1% | −26.74 | +0.48 | −26.26 | −6.44 |
| Minimum, 0.90 | Heston | 19.8% → 25.4% | +18.63 | −2.05 | +16.58 | +0.02 |
| Minimum, 0.90 | Volterra–Stein–Stein | 19.8% → 27.6% | +22.77 | −1.21 | +21.55 | +1.41 |
| Minimum, 0.90 | Rough Bergomi | 9.6% → 14.6% | +14.87 | −2.50 | +12.37 | +0.48 |

Trigger frequency explains most of the price change. For example, in Heston the maximum-trigger put falls by 19.34 bp even though the conditional payoff increases. The minimum-trigger put rises by 16.58 bp even though the conditional payoff falls. The area adds a smaller effect beyond the previous VIX at these barriers. [Full trigger and conditional payoff decomposition](../example/asian_memory.csv)

## How much information does a signature constraint add?

| Reference model | Fixed blocks | Plus VIX 2–3 moment | Plus both adjacent moments |
| --- | ---: | ---: | ---: |
| Heston | 7,750 | 7,749 | 7,748 |
| Volterra–Stein–Stein | 5,792 | 5,791 | 5,790 |
| Rough Bergomi | 5,283 | 5,282 | 5,281 |

These are affine dimensions, or the numbers of independent directions in which the joint path probabilities can vary. Each targeted moment removes one direction. Each displayed set still contains uncountably many laws. The expected global level-two tensor is already fixed by the blocks. Imposing the exact training-grid global tensor makes the set empty in this experiment because the hard target disagrees with that fixed value.

Losing one dimension need not narrow the price interval of a particular payoff. The 2–3 moment leaves the calendar bounds unchanged at every tested strike. In a separate diagnostic, supplying the **3–4 squared-spread moment to the bound solver** narrows the strike-zero calendar intervals below. The third column imposes both spread moments. All three interval comparisons use the same blocks and SPX kernels.

| Reference model | Fixed-block interval (VIX points) | Both moments (VIX points) | Width reduction |
| --- | ---: | ---: | ---: |
| Heston | [0.640, 5.073] | [0.933, 1.760] | 81.3% |
| Volterra–Stein–Stein | [0.574, 5.763] | [1.157, 2.254] | 78.8% |
| Rough Bergomi | [0.875, 5.482] | [1.268, 2.378] | 75.9% |

The same two moments narrow the Asian-put intervals by less than 1% at the representative barriers. The calendar diagnostic measures the information supplied by a quote from the payoff’s own VIX window. The forecasting experiment measures how far a quote from an earlier window can travel. [Admissible-set dimensions](../example/dimensions.csv) · [Numerical bounds](../example/bounds.csv) · [Methods](methods.md)
