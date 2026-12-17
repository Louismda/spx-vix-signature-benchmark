# Pricing and bounds

All tables use seed 94732. The reported errors are mean absolute errors across the six strikes or five barriers relative to independent raw Monte Carlo. The CSVs also report errors against the same test observations mapped to the training grid. The two runs change sample sizes, time mesh and grid together.

## VIX calendar 3–4

![Research calendar](../example/research_vix_calendar_3_4.png)

Research errors in VIX points are shown below. Stitching and moment-only agree because the last VIX transition and the joint law of VIX 3 and SPX 4 are unchanged. Transfer carries the multiplier from 2–3 to 3–4. The learned priors observe the 3–4 transition in the training sample, so the two experiments use different information.

| Generator | Stitching | Transfer | Area | Linear 2 | Linear 3 | Linear 4 | Softmax 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Heston | 1.696 | 0.082 | 1.009 | 0.115 | 0.107 | 0.105 | 0.140 |
| Volterra–Stein–Stein | 1.937 | 0.151 | 1.031 | 0.331 | 0.317 | 0.320 | 0.407 |
| Rough Bergomi | 1.716 | 0.410 | 0.890 | 0.350 | 0.359 | 0.362 | 0.483 |

Higher orders improve the Heston fit slightly. Order 3 has the lowest linear-prior error for Volterra–Stein–Stein, and order 2 for rough Bergomi. The change from the original area baseline also changes the interpolation, channels, estimation and available training information. It cannot be attributed to tensor order alone.

### Zero-strike calendar intervals

The 2–3 quote alone leaves every calendar interval unchanged. The last column measures the reduction in width after imposing both quotes relative to fixed blocks alone. This diagnostic uses extra information specific to the priced window.

| Run | Generator | Blocks or blocks + 2–3 | Both moments | Reduction |
|---|---|---:|---:|---:|
| Quick | Heston | [0.640, 5.073] | [0.933, 1.760] | 81.3% |
| Quick | Volterra–Stein–Stein | [0.574, 5.763] | [1.157, 2.254] | 78.8% |
| Quick | Rough Bergomi | [0.875, 5.482] | [1.268, 2.378] | 75.9% |
| Research | Heston | [0.483, 5.440] | [0.808, 1.997] | 76.0% |
| Research | Volterra–Stein–Stein | [0.930, 6.164] | [0.993, 2.347] | 74.1% |
| Research | Rough Bergomi | [1.337, 5.779] | [1.351, 2.340] | 77.8% |

## SPX Asian puts

The maximum trigger needs one VIX observation above or at the barrier. The minimum trigger requires all four. In the research run stitching has the smallest maximum-trigger error in all three markets. All four learned priors improve on stitching for the minimum trigger, but errors remain large. At barriers 1.20 for the maximum and 0.90 for the minimum, additional moments reduce interval widths by at most 1.11% in either run.

![Maximum trigger, research](../example/research_asian_put_vix_maximum.png)

![Minimum trigger, research](../example/research_asian_put_vix_minimum.png)

The bottom panels compare the same three sets of admissible laws at every level. The original simulation need not share the LP-selected blocks or conditional SPX kernels. Even gridded Monte Carlo can fall outside those bounds. A learned prior is required to preserve the blocks, while the moment-only and transfer forecasts must also match the 2–3 quote.

## Data

| Output | Quick | Research |
|---|---|---|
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
