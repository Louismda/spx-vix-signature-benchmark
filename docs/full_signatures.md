# Full signature priors

## Information available at each fixing

At fixing $i$, form a path from the observed prefix $(S_1,V_1,\ldots,V_{i-1},S_i)$. Start at the origin with $S_0=1$, $V_0=0.20$. Time is measured in months. First advance time and log spot together by $(1,\log(S_k/S_{k-1})/0.15,0)$. For $k<i$ append $(0,0,(V_k-V_{k-1})/0.10)$. Stop before observing $V_i$. This interpolation differs from the original two-channel area baseline.

For each segment $d$, Chen's identity updates level $k$ using the previous levels $H$:

$$H'_k=\sum_{j=0}^k H_{k-j}\otimes d^{\otimes j}/j!.$$

The flattened tensor includes the empty word and all words in T, S, V order. The dimensions are 13, 40 and 121. No area quantization or feature clipping is used here.

## Training and projection

Each synthetic market and fixing has separate coefficients. The first fixing uses the common conditional law given spot. For fixings 2 through 4, compress identical gridded training observations and weight them by empirical frequency. Write $z(v)=(v-0.20)/0.10$.

* **Linear Sig N** fits $m(h)=\theta^\top H^N(h)$ by mean squared error plus $0.001\|\theta_{1:}\|^2$, excluding the intercept. The variance is the training residual mean square with a floor of $10^{-6}$. Normalize Gaussian density values at the VIX nodes to define discrete prior probabilities.
* **Softmax Sig 4** fits one coefficient vector per VIX node by mean cross-entropy plus $0.0005\|\Theta_{1:}\|_F^2$. The prior is the softmax of the resulting logits.

Within each current SPX node, Sinkhorn projects the prior onto the incoming history masses and the fixed current VIX masses. The next SPX kernel stays fixed. For the linear priors, expanding the Gaussian log density leaves the interaction $m(h)z(v)/\sigma^2$ after row and column scaling. Any component of the mean constant across histories at that spot cancels. Coefficients describe the prior, not the final conditional mean.

## Reading the comparison

The learned priors use joint simulated training observations at **every** fixing. In particular, they see training pairs from the VIX calendar window. The independent test paths never enter the fit. This measures generalization to fresh paths from the same generator. The moment-transfer method has a harder forecasting task because it only receives a dependence quote from an earlier window. The learned methods do not impose an exact 2–3 moment or alter the robust bounds.

Run `python -m benchmark --mode quick --bounds selected --output results`. Inspect `signature_coefficients.csv` for word coefficients, `checks.csv` for block residuals and the implied 2–3 moment, and `price_errors.csv` for raw and gridded Monte Carlo comparisons. The global tensor diagnostic still refers to the original two-channel level-two tensor.
