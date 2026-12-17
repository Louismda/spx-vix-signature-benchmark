# Monthly block selection

At date $i$, let $b_i(s,v,y)$ be the mass at $(S_i,V_i,S_{i+1})=(s,v,y)$. Each block satisfies both conditional identities at every active row, with $\Delta=30/365$ and VIX measured in decimals.

$$\sum_y (y-s)b_i(s,v,y)=0,\qquad
\sum_y [-2\log(y/s)/\Delta-v^2]b_i(s,v,y)=0.$$

Neighboring SPX marginals agree. Empirical VIX bin masses are fixed, and two auxiliary couplings certify feasibility on either side of the training 2–3 squared-spread quote. The first linear program minimizes weighted absolute vanilla price errors. The second may increase the mean error by at most 0.25 weighted units.

## Preserving SPX–VIX dependence

The second program selects a feasible approximation to the synthetic training pairs. For $k=i,i+1$, let $P_{ik}$ be the fitted law of $(S_k,V_i)$ and $\widehat P_{ik}$ the empirical frequencies of that pair on the training grid. Standardize current spot by $z_i(s)=(s-\widehat\mu_i)/\widehat\sigma_i$ using the gridded training sample. The objective is

$$\sum_i\left[\sum_{k=i}^{i+1}\lVert P_{ik}-\widehat P_{ik}\rVert_1+
\sum_v\left|\sum_s z_i(s)(P_{ii}(s,v)-\widehat P_{ii}(s,v))\right|\right].$$

The first term matches the joint frequencies at both endpoints. The second is the VIX-bin-mass-weighted absolute error in conditional mean standardized SPX. It penalizes moving probability a large distance across spot nodes even when the change in frequency is small. All targets are fixed before the solve. Absolute deviations use nonnegative slack variables.

These pair distributions supply information beyond the vanilla panel. They are soft targets because rounding simulated paths onto a grid can violate the conditional identities. No test frequencies, exotic payoffs or 3–4 VIX spread quotes enter block selection. The two runs report fitted, training and independent test correlations in the pairs tables. Rows with equal date indices measure contemporaneous dependence.

## Path laws and bounds

All methods share the fitted blocks and the conditional SPX transition $K_i(y\mid s,v)=b_i(s,v,y)/\sum_w b_i(s,v,w)$. They vary the coupling between the incoming history and current VIX at each spot. Stitching uses conditional independence. Other point laws rescale their weights to match both margins using Sinkhorn. See [Signature prior](full_signatures.md) for the learned weights.

The three intervals minimize and maximize each payoff over nonnegative history flows. The first fixes blocks and SPX kernels. The second adds the exact training constraint $q_{23}=\mathbb E[(100(V_3-V_2))^2]$. The third also imposes $q_{34}$ on the next window. These bounds depend on the chosen blocks. The empirical test law need not satisfy those restrictions.

The monthly construction follows the dispersion-constrained martingale transport framework of [Julien Guyon](https://doi.org/10.1007/s00780-023-00524-y). The synthetic markets use [Heston](https://doi.org/10.1093/rfs/6.2.327), [Bayer, Friz and Gatheral](https://csasc2016.iec.cat/files/2015/04/bayer.pdf) and the normalized scalar model from equation (1.4) of *Fourier Pricing in Multi-Asset Quadratic Gaussian Volterra Model* by Abi Jaber, Crépey, Guellil and Mudarra.
