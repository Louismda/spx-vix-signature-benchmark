# Payoff-aware Signature MOT Bounds

[Monthly blocks](docs/methods.md) · [First SigMMD experiment](SigMMD%20benchmark.md) · [All results](example/aware) · [Feature maps](benchmark/aware_features.py)

How much can we learn about a barrier Asian put from expected signatures when **the barrier itself is held out**?

**Across all ten barriers**, the two-fold experiment removes 20.13% of the fixed-block width on average for the maximum trigger and 15.96% for the minimum trigger. It uses signed SPX averages crossed with VIX events at other barriers. The intervals contain 29 of 30 independent gridded test means and 20 of 30 raw means. Fixed blocks alone contain 23 of the 30 raw means. A gain in identification on the grid can cost accuracy off it.

![Two-fold held-out prices, raw and grid benchmarks and fixed-block bounds](example/aware/holdout.png)

Each gray segment shows the fixed-block interval. Blue uses training information from the opposite fold. The point lies on the blue segment. Values are bp of initial SPX notional. Neighboring levels can have the same price on the three-node VIX grid. Each contract is priced under the feature set fitted for its fold. [All 30 observations](example/aware/barriers.csv).

## What the payoff needs

Write $A=(S_1+S_2+S_3+S_4)/4$, $D=(1-A)/0.15$ and $U=\max_i V_i/\bar V$, $L=\min_i V_i/\bar V$. Here $\bar V$ is the mean of the four training VIX forwards. Use $Z_b=1_{\{U\ge b\}}$ or $1_{\{L\ge b\}}$. The second event requires all four observations to reach the barrier. With zero rates,

$$H=1500D^+Z_b,\qquad \mathbb E[H]=1500\,\mathbb P(Z_b=1)\,\mathbb E[D^+\mid Z_b=1].$$

The first benchmark leaves wide intervals for both products. Even if the price of an unconditional Asian put barely changes, its losses can fall on different sides of a VIX barrier. The probability of triggering and the conditional loss can both move.

The mixed feature $DZ_b$ captures signed downside before applying the positive part. Since $D^+=D+(-D)^+$, fixing its expectation on the event still leaves the contribution from above-strike averages unknown. We never include $D^+Z_b$ as a calibration coordinate.

### Why these are signature features

For two channels starting at zero, with terminal values $D$ and $Z$, the shuffle identity gives $S^{DZ}+S^{ZD}=DZ$. The sum of the three distinct words with two D letters and one Z, multiplied by two, gives $D^2Z$. The same identity applies to a smooth gate. The experiment evaluates these selected sums directly. They give a small, interpretable subset of the signature of an augmented path. They do not retain all the individual words or their ordering.

The full six-channel experiment keeps the time, log spot and VIX interpolation of the [Signature prior](docs/full_signatures.md), including the fifth spot move. At the first four spot moves it adds $(S_i-1)/(4\cdot0.15)$ to a cumulative channel. The other two channels track the running maximum and minimum of the **observed** VIX fixings, centered at 0.20 and divided by 0.10. Both start at zero and move with each VIX update. The initial VIX is not included in the extrema. The terminal cumulative coordinate is $-D$. Chen multiplication on the nine straight segments gives 42 or 258 nonconstant coordinates through degree two or three.

## What is held out?

All targets use gridded synthetic training paths. The independent test paths enter only the reference prices, trigger frequencies and errors. The experiment is conditional on the [common calibrated blocks and next-SPX kernels](docs/methods.md). Those blocks already use simulated SPX–VIX pairs. These results do not assume that the full feature panel can be recovered from vanilla options.

1. **Two-fold barrier experiment.** Take the union of the five maximum and five minimum contract levels. For each barrier record the binary comparison at every date and VIX node. Group equal vectors, order groups by their lowest level and alternate groups between folds. Train on one representative per group in the opposite fold, with both extrema and their signed products. Price all contracts in the held-out groups and reverse the roles. This uses one training sample and one independent simulation test per market. Each nominal level has equal weight even when two levels coincide on the grid.
2. **Selected-level comparison.** Hold out maximum 1.20 and minimum 0.90 together. Start with cuts from 0.50 to 1.60 in steps of 0.05. Remove constant node comparisons, duplicates and every vector identical to either held-out cut. Use the first surviving representative of each group. This denser panel differs from the two-fold design. The CSVs list the retained cuts for each market and seed.
3. **Same-barrier diagnostic.** Supply the actual two event probabilities, then also their signed cross moments. These rows use additional information and are never counted as held-out results. The historical column names `oracle_hit` and `oracle_mix` refer to knowledge of the event definition. The estimates still come from finite training samples.

Holding out a cut removes direct duplicates. Other cuts, smooth gates and extrema still carry indirect information about that event, especially on a coarse grid. This is interpolation or extrapolation across barriers within a simulated market, not a future market regime test.

### All levels, two folds

| Family | Barrier | Mean width reduction | Grid means inside | Raw means inside |
|---|---:|---:|---:|---:|
| Maximum | 1.00 | 16.45% | 3/3 | 1/3 |
| | 1.10 | 12.85% | 3/3 | 2/3 |
| | 1.20 | 12.85% | 3/3 | 3/3 |
| | 1.30 | 13.48% | 3/3 | 3/3 |
| | 1.40 | 45.00% | 3/3 | 1/3 |
| Minimum | 0.70 | 9.89% | 3/3 | 1/3 |
| | 0.80 | 9.75% | 3/3 | 2/3 |
| | 0.90 | 12.46% | 3/3 | 3/3 |
| | 1.00 | 32.85% | 3/3 | 2/3 |
| | 1.10 | 14.84% | 2/3 | 2/3 |

At maximum 1.40 all three raw prices were inside the original intervals. Only one survives the restriction. At 1.00 the original blocks already miss two raw prices. The [level table](example/aware/levels.csv) distinguishes width from average absolute point error.

## Common optimization

Write $Ax=b,\ x\ge0$ for the history flow equations. Each feature and payoff is integrated over the last SPX kernel to give linear coefficients in $x$. For each map $\phi$ form $F$ and training mean $\hat\mu$. The linear kernel on this map gives the finite MMD $d(x)=\|Fx-\hat\mu\|_2$. We use the [first benchmark's conic solver](benchmark/sigmmd.py) and radius rule

$$d_*=\min_{Ax=b,\ x\ge0}d(x),\qquad \varepsilon=d_*+\alpha(d(x_{\rm stitch})-d_*).$$

At $\alpha=0.01$ the ball leaves 1% of the gap between the best feasible distance and stitching. Minimize and maximize $c^\top x$ over the intersection. The point estimate minimizes squared Euclidean distance to stitching in flow coordinates in the same ball. Each method replaces the feature map, except for the exact Heston diagnostic below. Recomputing the radius changes the budget, so adding features need not give nested intervals. Report the mean of $100(1-W/W_{\rm blocks})$ within each product. Intervals describe identification under the restrictions, without a confidence level.

## Twenty feature sets at the two selected levels

![Width reductions for twenty maps](example/aware/methods.png)

Dots give the three-market average for seed 94732. Lines span the market minimum and maximum. Red uses the evaluated barriers. In the labels, loss means signed $D$, without a positive part. The [method table](example/aware/methods.csv) includes feature rank, median reduction, widths, inclusion counts and point errors. The last column below pools the two products and counts independent grid test means inside the intervals.

| Map | Maximum 1.20 | Minimum 0.90 | Grid inside |
|---|---:|---:|---:|
| Global 3 + local VV | 0.62% | 6.25% | 6/6 |
| Global 3 | 0.40% | 4.12% | 6/6 |
| Global 4 | 1.87% | 10.58% | 6/6 |
| Global 5 | 3.50% | 14.13% | 6/6 |
| Global 6, Nyström | 8.65% | 19.53% | 6/6 |
| Augmented 2 | 14.46% | 8.86% | 6/6 |
| Augmented 3 | 30.12% | 16.48% | 6/6 |
| Extrema | 3.41% | 4.60% | 6/6 |
| Extrema with signed cross moments | 31.76% | 25.05% | 6/6 |
| Other barrier probabilities | 0.97% | 2.07% | 6/6 |
| Add $DZ$ | 10.34% | 17.90% | 6/6 |
| Add $DZ$ and $D^2Z$ | 59.66% | 57.10% | 5/6 |
| Smooth gates, 0.03 | 32.42% | 23.46% | 6/6 |
| Smooth gates, 0.08 | 49.41% | 30.31% | 6/6 |
| Gaussian features on global 3 | 54.74% | 71.38% | 4/6 |
| Gaussian features on state | 57.28% | 34.19% | 6/6 |
| Dual selection | 7.31% | 0.57% | 6/6 |
| Random selection | 2.17% | 4.84% | 6/6 |
| Same barrier probabilities | 5.51% | 10.48% | 6/6 |
| Same barriers with $DZ$ | 61.35% | 51.09% | 6/6 |

### Order versus representation

The full global maps have 39, 120 and 363 nonconstant words. Their ranks after eliminating fixed-block directions are 6, 40 and 148. Full augmented signatures have ranks 22 and 165. At similar effective ranks the six-channel order-three map reduces the maximum width by 30.12%, compared with 3.50% for global order five. Its advantage for the minimum is just 2.35 percentage points.

A simpler comparison isolates the signed average interaction. Write $h=(\max V-0.20)/0.10$ and $l=(\min V-0.20)/0.10$. The extrema map uses $(h,l,h^2,hl,l^2)$. Adding just $Dh,Dl$ raises the average reductions from 3.41% and 4.60% to 31.76% and 25.05%. This seven-coordinate map uses no barrier levels. It gives smaller average point errors against raw prices than the full augmented order-three map for both families.

For other-barrier features use each retained cut for both extrema. The degree-three extension adds the second signed moment on the event. The smooth versions replace each digital by $1/(1+\exp(-(u-b)/\tau))$ for $u=U,L$ and keep the gate and its product with $D$. Width gains from the square can come at a cost. On the minimum, one of three gridded means and one of three raw means fall outside the degree-three interval.

### Nonlinear kernels and compression

Global order six uses 1,092 coordinates before projection. Project them onto the span of 24 randomly selected gridded training signatures by SVD, discarding singular values below $10^{-10}$. This is a Nyström approximation to the finite linear kernel. It changes both order and projection, so it cannot isolate the effect of degree six.

For the Gaussian comparison use either the order-three global vector divided by eight, or the terminal state $(D,h,l)$. Use 12 independent standard Gaussian frequencies, both sine and cosine, scaled by $1/\sqrt{12}$. This approximates a unit-bandwidth Gaussian kernel on the specified inputs. The state map is a nonlinear control on terminal quantities. Only the global version uses the original signature as its input. Frequency and landmark seeds are fixed at 128. Neither approximation computes an infinite signature kernel or forms a dense path Gram matrix.

The global Gaussian map produces the narrowest minimum intervals on this panel but includes only one of three grid test means for that product. For the state map the corresponding count is three of three. Reporting only width would favor a specification that misses two gridded references.

### Dual selection

For a fixed ball, an upper bound is obtained by minimizing

$$b^\top y+\hat\mu^\top\lambda+\varepsilon\|\lambda\|_2,\qquad A^\top y+F^\top\lambda\ge c.$$

A large absolute coefficient indicates local sensitivity to a target, conditional on this payoff, scaling and radius. The [selection experiment](benchmark/aware_dual.py) starts from other-barrier indicators and signed products. Remove fixed rows and fit a pilot ball on the remaining original coordinates. For each family choose the training event nearest 50% probability under stitching. Sum absolute target multipliers across the two signs and the two pilot payoffs, in the solver's scaled objective units. Retain the six largest scores, rebuild the ball and compare with six live coordinates sampled without replacement using seed 814.

The dual subset beats that one random draw on the maximum and loses on the minimum. The pilot contracts differ from the evaluated contracts. Local multiplier size need not transfer across products, and correlated features can share the same signal. The [interval file](example/aware/intervals.csv) records pilot levels and selected words.

## Prices and stability

These are the [full augmented order-three prices](example/aware/intervals.csv) at seed 94732, in bp. The average width reduction conceals considerable variation across generators.

| Market | Trigger | Blocks | Augmented 3 | Point | Grid MC | Raw MC |
|---|---|---:|---:|---:|---:|---:|
| Heston | Maximum | 214.94–303.28 | 227.76–302.97 | 277.34 | 266.45 | 263.19 |
| Volterra–Stein–Stein | Maximum | 190.02–284.66 | 215.21–270.75 | 247.07 | 263.34 | 273.03 |
| Rough Bergomi | Maximum | 177.64–275.56 | 202.18–266.63 | 240.80 | 250.79 | 250.30 |
| Heston | Minimum | 186.21–277.67 | 191.25–277.16 | 251.46 | 228.56 | 223.73 |
| Volterra–Stein–Stein | Minimum | 127.55–232.13 | 150.16–231.63 | 208.49 | 218.44 | 207.61 |
| Rough Bergomi | Minimum | 54.29–198.53 | 70.04–183.58 | 139.20 | 147.33 | 170.98 |

### Repeated simulations

Seven methods were repeated at seeds 94732, 94733 and 94734. Entries give maximum / minimum in that order. Each side averages over nine market–seed pairs. Grid and raw counts pool both products. These [repetitions](example/aware/seeds.csv) vary the simulations and refit the blocks and cut lists. They do not vary the random Fourier basis. Three seeds provide a sensitivity check, not a population ranking.

| Map | Reduction (%) | Grid MAE (bp) | Raw MAE (bp) | Grid inside | Raw inside |
|---|---:|---:|---:|---:|---:|
| Global 3 + local VV | 0.62 / 6.18 | 21.44 / 17.03 | 24.94 / 21.50 | 18/18 | 18/18 |
| Extrema and cross moments | 32.30 / 25.07 | 4.52 / 14.04 | 7.20 / 12.50 | 18/18 | 18/18 |
| Other barriers with $DZ$ | 11.61 / 17.10 | 11.37 / 13.50 | 14.88 / 17.67 | 18/18 | 18/18 |
| Other barriers with $DZ,D^2Z$ | 58.98 / 56.04 | 5.60 / 16.84 | 8.26 / 12.41 | 15/18 | 15/18 |
| Smooth gates, 0.03 | 32.36 / 25.84 | 6.60 / 8.07 | 9.51 / 12.55 | 18/18 | 18/18 |
| Gaussian features on state | 56.72 / 32.32 | 2.65 / 8.92 | 5.96 / 8.12 | 18/18 | 18/18 |
| Same barriers with $DZ$ | 61.10 / 50.57 | 4.88 / 8.00 | 7.70 / 12.47 | 18/18 | 14/18 |

The state kernel is a useful benchmark for the two selected products. Its inputs require no contract barrier. The seven moments are easier to interpret and retain every reference in this panel. The mixed square has the stronger minimum reduction, but misses three minimum references on both scales. The three extra maps (extrema crosses, mixed square and state kernel) were chosen for repeats after the initial comparison. The repeated panel includes the original seed.

![Radius and seed sensitivity of hard, smooth and same-level gates](example/aware/sensitivity.png)

The top row varies the fraction of the distance gap at the original seed. The bottom row fixes it at 1%. For smooth gates at 0.03 the reduction falls from 37.04% to 13.21% on the maximum and from 45.46% to 12.14% on the minimum as the fraction increases from 0.1% to 5%. At 0.1% the maximum loses one raw reference. See the [radius table](example/aware/radii.csv).

## Heston on the research grid

The larger [Heston experiment](example/aware/research.csv) has four VIX nodes per fixing. Both selected barriers and their aliases remain excluded in the first two specifications. Each row uses training moments and its own ball.

| Trigger | Information | Interval (bp) | Point | Reduction | Grid MC | Raw MC |
|---|---|---:|---:|---:|---:|---:|
| Maximum | Blocks | 171.48–290.42 | | | 245.74 | 263.51 |
| | Other barriers with $DZ$ | 188.97–290.21 | 235.07 | 14.88% | 245.74 | 263.51 |
| | Smooth gates, 0.03 | 209.96–257.44 | 233.08 | 60.08% | 245.74 | 263.51 |
| | Same barriers with $DZ$ | 242.51–253.86 | 246.73 | 90.46% | 245.74 | 263.51 |
| Minimum | Blocks | 90.63–235.03 | | | 194.28 | 223.70 |
| | Other barriers with $DZ$ | 143.67–229.35 | 189.73 | 40.67% | 194.28 | 223.70 |
| | Smooth gates, 0.03 | 148.64–228.94 | 190.21 | 44.39% | 194.28 | 223.70 |
| | Same barriers with $DZ$ | 165.20–214.63 | 187.85 | 65.77% | 194.28 | 223.70 |

### Can we impose the moments exactly?

Here keep the original global 3 + local VV ball at its original radius 0.378641. Add exact constraints for **one** evaluated barrier at a time. First use the original point law's own targets as a feasible control. Then use gridded training targets. Independent linear programs bound each requested moment before the cone is imposed. [Feasibility and endpoints](example/aware/exact.csv).

| Target source | Exact information | Maximum interval | Minimum interval |
|---|---|---:|---:|
| Original point law | Trigger probability | 172.92–264.96 | 114.81–229.58 |
| Original point law | Probability and $DZ$ | 207.26–240.96 | 156.77–206.17 |
| Training paths | Trigger probability | 171.68–247.69 | 110.63–227.87 |
| Training paths | Probability and $DZ$ | Infeasible | 172.79–212.82 |

The point-law targets reproduce the previous diagnostic reductions of 71.66% and 65.79%. The resulting maximum interval excludes the grid price. When the training maximum probability is fixed at 0.47151, the blocks permit $\mathbb E[DZ]$ only between 0.03502 and 0.11406. Training requires 0.12500. No choice of the original signature radius can repair that conflict. This explains why the corresponding soft same-barrier experiment can have a positive distance floor and still return a price. The training minimum constraints are feasible and remove 72.28% of the width, although the raw price falls outside.

## Reproduction and checks

Use the [SigMMD environment](SigMMD%20benchmark.md) with the optional Clarabel dependency. The quick panel uses 25,000 training and 55,000 independent test paths per market and seed, one step per day and three VIX nodes. Research uses 100,000 and 200,000 paths with two steps per day. All simulations follow the existing seed split. The models are Heston, Volterra–Stein–Stein and rough Bergomi.

~~~sh
python -m pip install -e ".[sigmmd]"
python -m unittest discover -s tests
python -m benchmark.aware
python -m benchmark.aware_dual
python -m benchmark.aware_folds
python -m benchmark.aware_research
python -m benchmark.aware_report
~~~

Run the first experiment separately by market with `--market 0`, `1` or `2`. The four experiment commands write intermediate tables under `scratch/aware`. The final command assembles the [published CSVs and figures](example/aware). To redirect the run, use the same `--output` on the four experiments and pass that directory as `--input` to the report command.

The 240 selected-level quick rows, 30 cross-fit rows and six research rows include endpoint trigger probabilities, scales, fitted ranks, residuals and mean errors. The eight exact feasibility cases are separate. In the first three panels the largest recorded equality residual was below $6.0\times10^{-11}$, the largest absolute scaled objective gap below $7.9\times10^{-10}$ and the largest discrepancy between original and reduced norms below $3.2\times10^{-11}$. The solver accepts Solved and AlmostSolved subject to the same numerical checks. Residual fields are running maxima within a feature fit and the AlmostSolved count is cumulative within that fit. Do not sum it across rows. The [tests](tests/test_aware.py) check Chen coordinates, shuffle products, threshold aliases, fold separation, batching and a dual multiplier with an analytic value.

The comparison is conditional on a specific scaling, feasible set and radius rule. Very narrow intervals can reflect a mismatch between the training law and the feasible grid. For the two selected levels, joint information on the SPX average and VIX extrema is more useful than increasing the global signature order alone. For pricing across the whole barrier schedule, the two-fold results give the more direct evidence.
