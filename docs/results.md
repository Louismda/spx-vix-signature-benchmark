# Pricing and bounds for five SPX–VIX hybrids

[Payoff definitions](../README.md#five-hybrid-spxvix-contracts) · [Monthly calibration](methods.md) · [Quick data](../example/hybrid/quick.csv) · [Research data](../example/hybrid/research.csv)

**The choice of reference changes the ranking.** In research mode, moment-only calibration has the lowest mean absolute error against raw Monte Carlo (36.86 bp). Against the same paths mapped to the training grid, transfer leads (13.49 bp). The signature prior performs best on the minimum-VIX call against raw Monte Carlo, but has the largest error on the weighted put.

## Pricing errors

Each entry is a mean absolute error in basis points of initial SPX notional. Each run gives equal weight to 75 prices across five products, five levels and three generators. Bold marks the lowest error in each row.

| Run and reference | Stitching | Moment only | Transfer | Previous VIX | Signed area | Signature prior |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quick · raw | 47.78 | 46.20 | 45.18 | 45.69 | 46.21 | **44.83** |
| Quick · grid | 29.82 | 25.35 | 15.19 | 21.12 | 21.25 | **14.02** |
| Research · raw | 37.63 | **36.86** | 38.20 | 37.17 | 37.74 | 39.96 |
| Research · grid | 30.40 | 24.81 | **13.49** | 19.85 | 19.75 | 14.67 |

### Research errors by product against raw Monte Carlo

| Contract | Stitching | Moment only | Transfer | Previous VIX | Signed area | Signature prior |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Asian put | 18.94 | **18.57** | 22.29 | 20.03 | 20.43 | 29.30 |
| Lookback put | 46.05 | 43.22 | 44.15 | **42.20** | 42.44 | 46.83 |
| Weighted put | **63.16** | 68.34 | 86.19 | 75.45 | 76.37 | 90.46 |
| SPX call | 43.96 | 37.47 | 19.60 | 30.60 | 31.86 | **13.74** |
| Double lookback | **16.05** | 16.71 | 18.76 | 17.54 | 17.62 | 19.49 |

The maximum VIX triggers the Asian and lookback puts and scales the weighted put. The call requires all four VIX observations to exceed the barrier. The double lookback multiplies the SPX lookback loss by the VIX excess in decimal units. Each row averages 15 prices.

![Research price curves for five hybrids under Heston, Volterra–Stein–Stein and rough Bergomi](../example/hybrid/research.svg)

The chart compares two fitted laws with both Monte Carlo references. The signature prior learns from joint training histories through the fourth fixing. Transfer reuses a multiplier calibrated to the squared VIX spread between fixings 2 and 3. These methods use different information.

## Research prices and bounds

All prices and intervals below are in bp. The level is the SPX strike divided by initial spot for the weighted put. For the other products it is the barrier divided by the mean training VIX forward. VSS denotes Volterra–Stein–Stein and rBergomi denotes rough Bergomi.

| Contract | Model | Level | Raw MC | Grid MC | Signature prior | Fixed blocks | + 2–3 | + 2–3 and 3–4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Asian put | Heston | 1.20 | 263.51 | 245.74 | 217.78 | [171.48, 290.42] | [171.49, 290.42] | [171.49, 290.42] |
| Asian put | VSS | 1.20 | 273.15 | 246.04 | 219.45 | [156.83, 290.59] | [156.83, 290.59] | [156.83, 290.59] |
| Asian put | rBergomi | 1.20 | 249.65 | 235.04 | 204.07 | [146.82, 278.85] | [146.82, 278.81] | [146.82, 278.81] |
| Lookback put | Heston | 1.20 | 510.59 | 461.39 | 431.93 | [337.74, 573.50] | [337.74, 573.10] | [337.74, 573.10] |
| Lookback put | VSS | 1.20 | 534.46 | 465.55 | 443.63 | [322.79, 589.36] | [322.79, 588.36] | [322.79, 588.05] |
| Lookback put | rBergomi | 1.20 | 480.52 | 445.95 | 434.91 | [330.37, 593.28] | [330.37, 593.03] | [330.37, 592.93] |
| Weighted put | Heston | 1.00 | 635.45 | 538.31 | 576.52 | [544.75, 609.98] | [544.75, 609.98] | [544.75, 609.12] |
| Weighted put | VSS | 1.00 | 656.32 | 541.14 | 582.85 | [536.44, 617.63] | [536.44, 617.63] | [536.44, 617.60] |
| Weighted put | rBergomi | 1.00 | 686.77 | 528.71 | 561.99 | [513.34, 601.95] | [513.34, 601.91] | [513.34, 601.91] |
| SPX call | Heston | 0.90 | 57.05 | 41.37 | 42.87 | [0.00, 87.49] | [0.00, 87.49] | [0.00, 87.49] |
| SPX call | VSS | 0.90 | 59.09 | 47.58 | 55.61 | [0.00, 108.25] | [0.00, 108.25] | [0.00, 108.25] |
| SPX call | rBergomi | 0.90 | 54.00 | 44.94 | 49.77 | [0.00, 122.32] | [0.00, 122.32] | [0.00, 122.32] |
| Double lookback | Heston | 1.20 | 34.84 | 23.05 | 22.15 | [18.10, 28.85] | [18.10, 28.82] | [18.10, 28.36] |
| Double lookback | VSS | 1.20 | 45.72 | 29.51 | 28.64 | [21.53, 37.75] | [21.53, 37.66] | [21.53, 37.45] |
| Double lookback | rBergomi | 1.20 | 58.34 | 31.05 | 31.01 | [24.22, 41.47] | [24.22, 41.28] | [24.22, 40.98] |

The intervals optimize each payoff over laws that preserve the fitted monthly blocks and conditional SPX transitions. The next two columns add the 2–3 squared VIX spread moment and then the 3–4 moment. The latter is a diagnostic. Adding both moments reduces the interval width by less than **1.32 bp** across these 15 cases.

**Nine of 15 raw prices and 14 of 15 gridded prices lie inside the fixed-block intervals.** The raw weighted puts and double lookbacks exceed the upper bounds under all three generators. The gridded Heston weighted put lies below its lower bound. The intervals measure feasible prices conditional on calibration. They have no statistical coverage guarantee. Mapping test paths to the grid does not enforce the fitted blocks.

### How much does the grid matter?

For the at-the-money weighted put under rough Bergomi, the raw price is 686.77 bp and the gridded price is 528.71 bp. The paired change is **−158.06 bp** with a standard error of 1.88 bp. The signature prior gives 561.99 bp. It overprices the gridded reference and underprices the raw reference.

The SPX control variate reduces the estimated standard error for all 75 research prices. In the example above it falls from 3.63 to 2.51 bp. The rankings use unadjusted prices. Standard errors condition on the training sample and exclude time discretization and calibration uncertainty.

## Reproduction

Both runs use seed 94732 and independent training and test samples. Quick uses 25,000 training paths, 55,000 test paths, one step per day and three VIX nodes per fixing. Research uses 100,000 training paths, 200,000 test paths, two steps per day and four nodes. Several settings change together, so the comparison cannot isolate the effect of a finer VIX grid.

```sh
python -m pip install .
python -m benchmark --mode quick --bounds selected --seed 94732 --output quick
python -m benchmark --mode research --bounds selected --seed 94732 --output research
```

The two linked CSVs combine prices, precision diagnostics and bounds by generator, product and level from the [benchmark run](https://github.com/Louismda/spx-vix-signature-benchmark/actions/runs/52768102015). Blank bounds indicate levels skipped by `--bounds selected`. Use `--bounds all` for all levels.
