# Pricing and bounds

All tables use seed 94732. The reported errors are mean absolute errors across the six strikes or five barriers relative to independent raw Monte Carlo. The CSVs also report errors against the same test observations mapped to the training grid. The two runs change sample sizes, time mesh and grid together.

## Effect of the monthly block correction

The previous secondary objective favored independence of VIX and each SPX endpoint. The replacement uses [training pair frequencies and conditional SPX levels](methods.md). This adds information beyond vanilla options. The comparison below keeps the order-3 Signature prior, generator, seed and grid settings unchanged. Prices are basis points of notional for the minimum-trigger Asian put at 0.90 in research mode.

| Generator | [Previous fit](https://github.com/Louismda/spx-vix-signature-benchmark/blob/2fce403fe54339ec3b686571b15ea034752e302e/example/research_prices.csv) | Updated fit | Gridded test | Raw test |
|---|---:|---:|---:|---:|
| Heston | 71.93 | 175.03 | 194.28 | 223.70 |
| Volterra–Stein–Stein | 55.66 | 178.13 | 184.74 | 208.51 |
| Rough Bergomi | 61.26 | 124.53 | 144.56 | 168.31 |

Under Heston the fitted trigger probability is 29.37% versus 29.82% on the test grid. The mean put payoff conditional on triggering rose from 243.25 to 595.97 bp, compared with 651.42 bp on the grid. The first fixing still exhibits weak dependence. Fitted contemporaneous correlations are −0.278, −0.711, −0.655 and −0.577 against −0.629, −0.631, −0.625 and −0.615 on the independent test grid.

## VIX calendar 3–4

![Research calendar](../example/research_vix_calendar_3_4.png)

Research errors in VIX points are shown below. Stitching and moment-only agree because the last VIX transition and the joint law of VIX 3 and SPX 4 are unchanged. Transfer carries the multiplier from 2–3 to 3–4. The Signature prior observes the 3–4 transition in the training sample, so the two experiments use different information.

| Generator | Stitching | Transfer | Area | Signature prior |
|---|---:|---:|---:|---:|
| Heston | 0.959 | 0.156 | 0.636 | 0.117 |
| Rough Bergomi | 0.904 | 0.118 | 0.307 | 0.137 |
| Volterra–Stein–Stein | 1.140 | 0.193 | 0.566 | 0.100 |

The **Signature prior** uses order-3 linear regression. Its calendar error is lower than the signed-area baseline in all three markets. The comparison also changes the interpolation, channels and training information.

### Zero-strike calendar intervals

The 2–3 quote alone leaves every calendar interval unchanged. The last column measures the reduction in width after imposing both quotes relative to fixed blocks alone. This diagnostic uses extra information specific to the priced window.

| Run | Generator | Blocks or blocks + 2–3 | Both moments | Reduction |
|---|---|---:|---:|---:|
| Quick | Heston | [0.558, 3.804] | [1.023, 1.773] | 76.9% |
| Quick | Volterra–Stein–Stein | [0.634, 4.606] | [1.199, 2.243] | 73.7% |
| Quick | Rough Bergomi | [0.588, 4.485] | [1.308, 2.380] | 72.5% |
| Research | Heston | [0.639, 3.922] | [0.892, 1.980] | 66.8% |
| Research | Volterra–Stein–Stein | [0.525, 4.725] | [1.094, 2.473] | 67.2% |
| Research | Rough Bergomi | [0.399, 4.458] | [1.156, 2.558] | 65.5% |

## SPX Asian puts

The maximum trigger needs one VIX observation above or at the barrier. The minimum trigger requires all four. In the research run stitching has the smallest maximum-trigger error in all three markets. The Signature prior improves on stitching for the minimum trigger, but errors remain large. At the minimum barrier 0.90 the research fixed-block interval contains the gridded test price in all three markets. At 1.10 the gridded Heston test price still exceeds the upper bound.

![Maximum trigger, research](../example/research_asian_put_vix_maximum.png)

![Minimum trigger, research](../example/research_asian_put_vix_minimum.png)

The bottom panels compare the same three sets of admissible laws at every level. The original simulation need not share the LP-selected blocks or conditional SPX kernels. Even gridded Monte Carlo can fall outside those bounds. A learned prior is required to preserve the blocks, while the moment-only and transfer forecasts must also match the 2–3 quote.

## Data

| Output | Quick | Research |
|---|---|---|
| SPX–VIX pairs | [csv](../example/pairs.csv) | [csv](../example/research_pairs.csv) |
| prices | [csv](../example/prices.csv) | [csv](../example/research_prices.csv) |
| price errors | [csv](../example/price_errors.csv) | [csv](../example/research_price_errors.csv) |
| bounds | [csv](../example/bounds.csv) | [csv](../example/research_bounds.csv) |
| checks | [csv](../example/checks.csv) | [csv](../example/research_checks.csv) |
| dimensions | [csv](../example/dimensions.csv) | [csv](../example/research_dimensions.csv) |
| dependence | [csv](../example/dependence.csv) | [csv](../example/research_dependence.csv) |
| signature coefficients | [csv](../example/signature_coefficients.csv) | [csv](../example/research_signature_coefficients.csv) |
| asian memory | [csv](../example/asian_memory.csv) | [csv](../example/research_asian_memory.csv) |
| signatures | [csv](../example/signatures.csv) | [csv](../example/research_signatures.csv) |
| vanilla | [csv](../example/vanilla.csv) | [csv](../example/research_vanilla.csv) |
| calibration | [csv](../example/calibration.csv) | [csv](../example/research_calibration.csv) |
| settings | [json](../example/settings.json) | [json](../example/research_settings.json) |
| vix calendar 3 4 | [png](../example/vix_calendar_3_4.png) | [png](../example/research_vix_calendar_3_4.png) |
| asian put vix maximum | [png](../example/asian_put_vix_maximum.png) | [png](../example/research_asian_put_vix_maximum.png) |
| asian put vix minimum | [png](../example/asian_put_vix_minimum.png) | [png](../example/research_asian_put_vix_minimum.png) |
