# Fits of the displayed level-3 CX curves

Every displayed point with N <= 40 is used, for three SG states per family: uncolored, 2-colored, and 2-colored area-weighted at t=2.
Motzkin uses every integer N=1,...,40; Fredkin uses every even integer N=2,4,...,40. There are 40 observations per Motzkin curve and 20 per Fredkin curve, for 180 observations across six curves.
Zero-CX observations are included. No observations above N=40 enter any fit or the comparison figure.

Circuit implementations match plots/main_states.py: OneColorMotzkinDepthPrep, MotzkinCXPrep, WeightedMotzkinCXPrep(Fraction(2)), OneColorFredkinDepthPrep, FredkinAncillaPrep, and WeightedFredkinPrep(Fraction(2)).
Existing matching values were reused from the measurement cache and walk_variants_cx.csv. The depth-optimized colored and weighted Motzkin columns of that CSV were excluded because they use different implementations.
Missing values were measured with Qiskit 2.5.0, optimization level 3, basis cx/rz/sx/x, and seed 7. The older CSV used no fixed seed; every overlapping reused value agrees with the seed-7 cache.

## Primary fit

$$C(N)=aN^2+bN\log_2N+cN.$$

Both models omit constant terms. All coefficients are free. Ordinary least squares gives every point equal weight in CX-count units; column scaling only improves numerical conditioning.

| State | a | b | c | RMS residual (CX) | Maximum residual (CX) |
|---|---:|---:|---:|---:|---:|
| Motzkin uncolored | 0.797706 | 8.404340 | -9.010332 | 8.984 | 23.014 |
| Motzkin 2-colored | 3.285315 | 8.781100 | -12.658490 | 9.038 | 22.377 |
| Motzkin area-weighted | 3.140535 | 10.367152 | -16.440433 | 8.896 | 21.564 |
| Fredkin uncolored | 0.320676 | 2.534222 | -7.117079 | 5.792 | 13.295 |
| Fredkin 2-colored | 2.026750 | 3.591895 | -4.279029 | 6.012 | 11.800 |
| Fredkin area-weighted | 1.938494 | 4.390254 | -6.003770 | 6.415 | 12.137 |

Absolute gate-count residuals are defined at zero-CX points.
These coefficients describe the displayed N <= 40 range; they are not estimates of the limiting coefficients at infinite N.

## Model comparison

Both models use exactly the same complete set of displayed points:

- Quadratic: $aN^2+bN$.
- Logarithmic: $aN^2+bN\log_2N+cN$.

| State | Quadratic RMS (CX) | Logarithmic RMS (CX) |
|---|---:|---:|
| Motzkin uncolored | 25.385 | 8.984 |
| Motzkin 2-colored | 26.402 | 9.038 |
| Motzkin area-weighted | 30.608 | 8.896 |
| Fredkin uncolored | 9.283 | 5.792 |
| Fredkin 2-colored | 11.911 | 6.012 |
| Fredkin area-weighted | 14.110 | 6.415 |

The logarithmic model has the smaller RMS residual for every curve. The residual plot still shows structured size dependence.

## Reproduction

Run `.venv/Scripts/python.exe plots/cx_fits.py`.
The fitting range is fixed to every displayed point. The script reuses cached counts, measures missing counts, and regenerates the fits and diagnostic figure.
`plots/out/cx_fits.json` lists the exact fitting sites, all coefficients, and residual metrics. Its measurement cache retains earlier larger-N values, which are excluded from the current fits.
`plots/out/cx_fits.png` shows measured points and fits in red (uncolored), green (2-colored), and blue (area-weighted), plus absolute CX residuals.
Cached counts must be regenerated if the circuit implementation changes.
