# Motzkin CX-ratio extrapolation

The measured ratio increases from 2.441621 at N=40 to 4.153911 at N=1024. A direct free-limit fit gives 4.510483, about 4.09% above the earlier prediction 3.25/0.75 = 13/3 = 4.333333.

The extrapolation is sensitive to the fitted size range and model. These measurements do not robustly confirm 13/3 as the infinite-size limit of the optimization-level-3 circuits.

## Measurements

The preparations are the same uniform SG circuits used in the performance figures: OneColorMotzkinDepthPrep for uncolored Motzkin and MotzkinCXPrep for 2-colored Motzkin. All counts use Qiskit 2.5.0, basis cx/rz/sx/x, optimization level 3, and seed 7.

The 19 fitted sites are 40, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 288, 320, 352, 384, 512, 640, 768, 1024. Matching earlier counts through N=384 are reused from cx_fits.json. Both circuits were directly prepared and transpiled at N=512,640,768,1024. The earlier displayed-range fits through N=40 remain unchanged.

| N | Uncolored CX count | 2-colored CX count | Ratio |
|---:|---:|---:|---:|
| 40 | 2715 | 6629 | 2.441621 |
| 80 | 8641 | 24475 | 2.832427 |
| 160 | 28599 | 92273 | 3.226441 |
| 320 | 98829 | 354065 | 3.582602 |
| 384 | 138317 | 506213 | 3.659803 |
| 512 | 231533 | 886045 | 3.826863 |
| 640 | 353331 | 1376325 | 3.895285 |
| 768 | 500093 | 1973489 | 3.946244 |
| 1024 | 831251 | 3452943 | 4.153911 |

## Direct ratio fit

The three-parameter empirical model is

$$R(N)=1+\frac{L-1}{1+B\log_2(N)/N+C/N}.$$

The logarithmic and linear corrections vanish as N tends to infinity, so the model's limiting ratio is L. All three parameters are freely fitted by nonlinear least squares, giving equal weight to every measured ratio. The predicted value 13/3 is used only as a comparison line in the figure.

This model approximates mainly shared lower-order costs in the two circuits, with a quadratic added coloring cost. It assumes a finite limiting ratio; it is not an analytical proof of that assumption.

The fit to all 19 points gives

$$L=4.510482581,\qquad B=18.817227539,\qquad C=-44.303362971.$$

Its RMS residual is 0.024145 in ratio units, and its maximum absolute residual is 0.075883. The residuals represent systematic model mismatch in deterministic gate counts.

The figure shows R against N and against 1/N. The diamond at 1/N=0 marks the model's extrapolated limit. Shading shows the spread between lower-cutoff fits in the common range N>=160; it is not a statistical confidence interval.

| Minimum N | Points retained | Fitted limit L | RMS ratio residual |
|---:|---:|---:|---:|
| 40 | 19 | 4.510483 | 0.024145 |
| 64 | 17 | 4.574097 | 0.021699 |
| 96 | 15 | 4.623098 | 0.021430 |
| 128 | 13 | 4.686483 | 0.021030 |
| 160 | 12 | 4.734254 | 0.021045 |

The estimate also drifts when progressively larger measurements are included, with minimum N fixed at 40:

| Maximum N | Fitted limit L |
|---:|---:|
| 160 | 4.249731 |
| 224 | 4.264774 |
| 320 | 4.321096 |
| 384 | 4.325356 |
| 512 | 4.396297 |
| 640 | 4.414607 |
| 768 | 4.412397 |
| 1024 | 4.510483 |

Using only points through N=384 would have produced 4.325356, very close to 13/3. The larger directly measured points move that estimate upward. The latest result therefore does not support claiming that the earlier apparent agreement has converged.

## Independent count-fit check

Each CX count is also independently fitted by ordinary least squares to

$$C_i(N)=a_iN^2+b_iN\log_2(N)+c_iN,$$

without a constant term. Every point has equal weight in CX-count units. These fits give a limiting ratio a2/a1 under their own quadratic-leading assumption:

| Minimum N | Uncolored a1 | 2-colored a2 | a2/a1 |
|---:|---:|---:|---:|
| 40 | 0.623233 | 3.129601 | 5.021557 |
| 64 | 0.617451 | 3.124102 | 5.059675 |
| 96 | 0.608556 | 3.115640 | 5.119727 |
| 128 | 0.595013 | 3.102731 | 5.214563 |
| 160 | 0.585590 | 3.093755 | 5.283138 |

The difference from the direct ratio fit is further evidence of model sensitivity. Neither set of fitted leading coefficients should be treated as established asymptotic coefficients.

The added coloring cost itself is more stable: (CX2-CX1)/N^2 rises from 2.446250 at N=40 to 2.500240 at N=1024, close to the predicted 2.5. The uncertainty in the ratio primarily comes from the optimized uncolored count.

## Numerical optimization effect

Counting the emitted decomposition with the existing angle-pruning rule gives the following uncolored counts. These decomposition values are calculated with the counting helpers from plots/cx_counts.py and the preparation classes' dynamic-programming angle tables.

| N | Nominal decomposition | Decomposition after source pruning | Level-3 CX count | Further optimizer savings |
|---:|---:|---:|---:|---:|
| 384 | 138721 | 138721 | 138317 | 404 |
| 512 | 236481 | 236481 | 231533 | 4948 |
| 640 | 359375 | 359375 | 353331 | 6044 |
| 1024 | 878183 | 877975 | 831251 | 46724 |

Source pruning uses eps=1e-10. Most of the growing reduction comes from the optimizer.

A direct statevector check isolates one uncolored up-rotation prefix at N=1024, site m=384, with 640 sites remaining and heights 0,...,384. The prefix has 388 CX gates before optimization and 308 afterward. Starting from equal amplitudes on those reachable heights and target zero, the original and optimized outputs have infidelity about 6.56e-12. Thus some additional CX cancellations involve a small numerical approximation.

This is a check of one rotation block, not the full 1024-site state's fidelity. Its purpose is to demonstrate an optimizer effect relevant to extrapolating gate counts. Growing numerical cancellations weaken the assumption that optimization changes only subleading terms.

## Reproduction and outputs

Run `.venv/Scripts/python.exe plots/motzkin_cx_ratio.py` to reuse cached counts and regenerate the figure and fits. Missing measurements are directly transpiled and saved incrementally.

- plots/out/motzkin_cx_ratio.png: measured ratios, free-limit fit and extrapolation.
- plots/out/motzkin_cx_ratio.json: integer counts, exact fitting sites, compilation settings, parameters, residuals and range checks.
- plots/out/motzkin_cx_ratio_pruning.json: decomposition-count and isolated-rotation diagnostics.

The earlier N<=40 fit artifacts are preserved. Cached measurements must be regenerated when their preparation implementation or compilation settings change.

