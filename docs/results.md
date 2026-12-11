# Results

## Held-out VIX calendar

The level-two moment at fixing pair 2–3 was recovered to numerical tolerance in all three synthetic markets. The blocks and their SPX kernels were identical across methods. Imposing the 2–3 moment alone left every 3–4 calendar price and bound unchanged. Reusing the fitted multiplier at 3–4 improved the held-out price prediction.

Mean absolute errors across six strikes against raw Monte Carlo are in VIX points.

| Reference model | Quick stitching | Quick moment + transfer | Research stitching | Research moment + transfer |
| --- | ---: | ---: | ---: | ---: |
| Heston | 1.579 | 0.135 | 1.696 | 0.082 |
| Volterra–Stein–Stein | 1.745 | 0.171 | 1.937 | 0.151 |
| Rough Bergomi | 1.437 | 0.117 | 1.716 | 0.410 |

The quick and research runs use the same seed with different Monte Carlo sample sizes, time meshes and VIX grids. They are numerical sensitivity checks for this experiment. [Quick price errors](../example/price_errors.csv) · [Research price errors](../example/research_price_errors.csv)

## How much information does a signature constraint add?

| Reference model | Fixed blocks | Plus VIX 2–3 moment | Plus both adjacent moments |
| --- | ---: | ---: | ---: |
| Heston | 7,750 | 7,749 | 7,748 |
| Volterra–Stein–Stein | 5,792 | 5,791 | 5,790 |
| Rough Bergomi | 5,283 | 5,282 | 5,281 |

These are affine dimensions. All the displayed sets have continuum cardinality. Imposing the global level-two tensor implied by the blocks leaves the dimension unchanged. Imposing the exact training-grid global tensor gives an empty set in each case because its expected tensor differs from the value fixed by the calibrated blocks.

An additional information experiment supplied the VIX 3–4 squared-spread moment **only to the bound solver**. At strike zero it narrowed the calendar interval by 81% in Heston, 79% in Volterra–Stein–Stein, and 76% in rough Bergomi, relative to using the fixed blocks alone. This is the value of knowing an additional dependence quote from the same VIX window. The held-out price forecasts never use this quote. [Dimensions](../example/dimensions.csv) · [Bounds](../example/bounds.csv)

## Asian puts and the source of the memory effect

Against raw Monte Carlo in the quick run, transferring the moment improved the minimum-trigger put in all three markets, but worsened the maximum-trigger put in all three. The errors on the minimum-trigger put remained large. Two VIX spread moments narrowed the bounds by less than 1% at the representative Asian thresholds. These prices depend on SPX–VIX path dependence beyond what is captured by squared VIX spreads.

At the representative maximum threshold of 1.20 times the average VIX forward, the state model was about 19–27 bp cheaper than its own Markovization. The trigger became less frequent. At the representative minimum threshold of 0.90, the state model was about 12–22 bp more expensive because the trigger became more frequent. Conditional put severity partly offset the probability effect in most cases.

Beyond the preceding-VIX control, adding the signed area changed the maximum-trigger prices by approximately −3 to −6 bp and the minimum-trigger prices by 0 to +1.4 bp at these thresholds. This is a fixed-block result under the stated prior and discretisation. The larger effects of state versus stitching do not, on their own, identify the effect of signed area. [Trigger and severity decomposition](../example/asian_memory.csv)
