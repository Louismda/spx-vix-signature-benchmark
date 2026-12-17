# Mathematical formulation

[Read the six-page note](mathematics.pdf) · [LaTeX source](mathematics.tex) · [Full signature implementation](full_signatures.md)

| Page | Question |
|---:|---|
| 1 | Which monthly constraints follow from the martingale and log contract identities? |
| 2 | How can different path laws preserve all monthly blocks? |
| 3 | Which signature moments force memory? |
| 4 | How do relative entropy, Sinkhorn and the transfer multiplier select a law? |
| 5 | What do the Gaussian and categorical models learn from the time-augmented signature? |
| 6 | How are the point prices, robust intervals and reference simulations computed? |

The monthly construction follows the dispersion-constrained martingale transport framework of [Julien Guyon](https://doi.org/10.1007/s00780-023-00524-y). The synthetic markets use [Heston](https://doi.org/10.1093/rfs/6.2.327), [Bayer, Friz and Gatheral](https://csasc2016.iec.cat/files/2015/04/bayer.pdf) and the normalized scalar model from equation (1.4) of *Fourier Pricing in Multi-Asset Quadratic Gaussian Volterra Model* by Abi Jaber, Crépey, Guellil and Mudarra.
