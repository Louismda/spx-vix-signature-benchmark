# Benchmark specification

## Reference markets and observations

SPX is normalised to one with zero rates and dividends. There are four VIX fixings at days 30, 60, 90 and 120, and SPX observations at those dates and day 150. A fixing is the square root of conditional expected average variance over the following 30 days. VIX is stored as a decimal and converted to index points in the calendar payoff.

Heston uses exact CIR variance endpoints and trapezoidal integrated variance for SPX, with a conditional martingale adjustment for each numerical step. Heston VIX uses the analytic conditional mean of future CIR variance. Rough Bergomi uses a fractional Volterra driver, exponential variance normalisation and a log-Euler SPX scheme. The Volterra–Stein–Stein simulator uses a scalar restriction of Eq. (1.4) in *Fourier Pricing in Multi-Asset Quadratic Gaussian Volterra Model (working paper)* by Abi Jaber, Crépey, Guellil and Mudarra. Its signed volatility is proportional to the shifted-fractional Gaussian factor divided by its root mean square. Both Volterra schemes use cellwise kernel coefficients that preserve integrated squared kernel mass. Their VIX calculations integrate the conditional second moments of the chosen discretisation. No future simulated innovation enters a fixing.

Independent samples generate training quotes and test prices. The raw Monte Carlo estimate retains continuous simulated fixings. The gridded estimate applies grid rules derived on the training sample. It is a discretisation diagnostic and can differ from raw Monte Carlo, especially for the Asian barriers.

## Common monthly blocks

Let $b_i(s,v,y)$ be the mass at $(S_i,V_i,S_{i+1})=(s,v,y)$. The block LP imposes shared SPX marginals at neighbouring seams and $E[S_1]=1$. For each active pair $(s,v)$ the terminal-SPX kernel $K_i(y\mid s,v)$ satisfies

$$ E[Y\mid s,v]=s,\qquad E[-2\log(Y/s)/\Delta\mid s,v]=v^2,\qquad \Delta=30/365. $$

The objective first minimises weighted absolute vanilla price errors. The LP fixes VIX bin masses, with conditional bin means as VIX nodes, so VIX forwards are exact for the training sample. It screens infeasible $(s,v)$ rows using the convex lower envelope and the endpoint chord of the log contract. A second LP selects one common fit by penalising deviations of the two SPX–VIX pair marginals within each block from their product marginals. The average weighted quote error may increase by at most 0.25 units. This selection uses only the vanilla panel and the held-in dependence quote.

The common fit includes two auxiliary couplings of $(V_2,V_3)$ at each shared SPX node $S_3$. They preserve the same block marginals and realise squared-spread moments 0.05 VIX points squared below and above the training quote. This makes the observed moment feasible in the relative interior of the fixed-block set. The auxiliaries are feasibility witnesses. Every final law is constructed using the same fitted blocks, and the 3–4 seam receives no extra quote.

The exact price bounds condition on **both** the block masses and the terminal-SPX kernel at each history. Fixing this kernel ensures that full-history martingale and log-contract conditions continue to hold after changing VIX dependence. This additional restriction defines the benchmark's feasible universe.

## Stitching and its relation to the state model

The stitched law draws $S_1$ from the common marginal. At each step it draws $V_i$ from $b_i(v\mid S_i)$ and then $S_{i+1}$ from $K_i(y\mid S_i,V_i)$. A memory law replaces the first conditional draw with a kernel that also uses the observed history. Its own Markovization takes its exact $(S_i,V_i,S_{i+1})$ marginals and stitches them using only the shared SPX node. Since we enforce the common blocks exactly, both paths to the stitched law yield the same probabilities. [Guyon, dispersion-constrained martingale transport](https://ideas.repec.org/a/spr/finsto/v28y2024i1d10.1007_s00780-023-00524-y.html)

## Global level-two tensor

We use a piecewise-linear axis path. Starting at $(1,0.20)$, it moves to $S_1$ in the SPX coordinate. Each subsequent step updates VIX first and SPX second. Coordinates are scaled by $0.15$ and $0.10$, respectively. Chen's identity computes the iterated integrals with exact segment updates. With scaled endpoint $(s,v)$ and signed area $A=(SV-VS)/2$, the tensor entries are $(s^2/2,\ sv/2+A,\ sv/2-A,\ v^2/2)$.

The diagonal expectations are fixed by the endpoint marginals. The sum of the off-diagonal entries is the endpoint product, whose joint distribution is in the last block. The $SV$ entry accumulates $(S_i-1)(V_i-V_{i-1})$ up to the scale factor. The blocks contain both pair marginals $(S_i,V_i)$ and $(S_i,V_{i-1})$. Therefore every admissible law has the same expected global tensor. Imposing its fixed-block value is redundant. Imposing an exact training tensor that differs from this value makes the set empty. The exported tensor table and discrepancy show which situation applies.

## Targeted level-two moment and flow dimensions

The dependence quote is $q_{23}=E[(100(V_3-V_2))^2]$, computed on training VIX bins. The gridded and raw target moments are both reported. For each pre-fixing history $h$ ending at spot $s$, a flow variable assigns joint mass to $(h,V_i=v)$. Row sums equal incoming history probabilities. Column sums aggregated across histories ending at $s$ equal the fixed $(S_i,V_i)$ masses. The known next-SPX kernel transports each choice to the next histories. Exotic payoffs and the target moment are linear in these flows.

If a node has $H$ reachable histories and $J$ active VIX choices, the coupling matrix contributes $(H-1)(J-1)$ free dimensions. Earlier stages determine the row totals and the common block determines the column totals. Summing these contributions is valid because the stitched point is positive on the whole reachable support. The attainable range of $q_{23}$ follows from the monotone and antimonotone couplings of $V_2$ and $V_3$ conditional on $S_3$. A strictly interior target imposes one independent equality, so the resulting affine dimension is exactly one smaller.

The moment-only point law uses the minimum-relative-entropy coupling with the one held-in quote. At its calibrated seam the kernel has weights proportional to $\exp[\beta (100(v-v_{\rm prev}))^2]$, followed by row and column scaling. The multiplier $\beta$ is fitted by a scalar root search. At other seams, moment-only uses stitching. Since the 3–4 calendar depends on $V_3,V_4$, and the marginal of $(V_3,S_4)$ is fixed by block 3, this method has exactly the stitched calendar price. The forecast labelled **moment + transfer** reuses the fitted $\beta$ at other seams. This is a separate modelling assumption.

The price endpoints minimise and maximise each payoff over the stated flows, first with just the common block restrictions and then with the exact held-in moment. A primal feasibility and dual objective check accompanies every bound.

A separate information diagnostic also supplies the training-grid 3–4 squared-spread moment. It changes only the diagnostic intervals at the representative strike or barrier. Reachable 2–3 and 3–4 couplings can be chosen independently because each pair uses marginals determined by the common blocks. When both targets lie strictly inside their attainable intervals, the two equalities reduce the dimension by two. This diagnostic deliberately uses information from the payoff's own VIX window.

## Signature state

Before fixing $V_i$, the state contains $(S_i,V_{i-1},A_i)$, with the area updated recursively and projected to a uniform grid. Given the two endpoints, this area gives the remaining independent level-two coordinate. The prior weights are $\exp[(0.9z_{\rm prev}+0.6 a_i)z_i]$, with scaled VIX and area inputs clipped to $[-2,2]$. At each current SPX state, the algorithm rescales the weights so that pre-fixing state masses and the calibrated current VIX marginal both match. The preceding-VIX control uses the same formula with the area coefficient set to zero. The state prior is fixed in advance and its 2–3 quote residual is reported. The SPX kernel is identical in all the methods.

## Payoffs

- VIX calendar 3–4. $\max(100(V_4-V_3)-K,0)$ in VIX points.
- VIX-maximum Asian put. $10^4(1-\bar S)^+1_{\{\max_i V_i\ge a\bar F_V\}}$ in basis points of SPX notional.
- VIX-minimum Asian put. $10^4(1-\bar S)^+1_{\{\min_i V_i\ge a\bar F_V\}}$ in basis points of SPX notional.

Here $\bar S$ is the arithmetic mean of the four contemporaneous SPX fixings and $\bar F_V$ averages the four training VIX forwards. For each Asian put, the price is the trigger probability times the expected vanilla Asian payoff conditional on triggering. The difference between signature state and its own Markovization splits exactly as $(p_1-p_0)(a_0+a_1)/2+(a_1-a_0)(p_0+p_1)/2$. The terms measure the contributions of trigger frequency and conditional payoff, respectively. They are reported when both laws have positive trigger probability.

## Model references

- Steven Heston. *A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options*. [DOI](https://doi.org/10.1093/rfs/6.2.327)
- Christian Bayer, Peter Friz and Jim Gatheral. *Pricing under rough volatility*. [Paper](https://csasc2016.iec.cat/files/2015/04/bayer.pdf)
- Eduardo Abi Jaber, Stéphane Crépey, Maxime Guellil and Louis Mudarra. *Fourier Pricing in Multi-Asset Quadratic Gaussian Volterra Model (working paper)*, Eq. (1.4).
