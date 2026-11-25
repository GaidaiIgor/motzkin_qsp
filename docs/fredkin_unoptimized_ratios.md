# Unoptimized Fredkin CX and depth ratios

This repeats the Motzkin comparison for uniform uncolored and 2-colored Fredkin SG circuits. All 19 sizes from N=40 to N=1024 are directly prepared and transpiled at Qiskit optimization level 0, with generator angle pruning disabled.

Independent resource-cost fits give infinite-size ratios 19.978484 for CX and 2.675752 for depth. These agree with the nominal level-0 references 20 and 8/3=2.666667 to 0.11% and 0.34%, respectively. The earlier Fredkin depth estimate of 5 concerned optimized circuits; it is not the reference for this decomposition.

## Settings and measured ratios

Preparations are OneColorFredkinDepthPrep and FredkinAncillaPrep, using Qiskit 2.5.0, basis cx/rz/sx/x and seed 7. Circuit depth includes single-qubit gates. Level 0 disables transpiler optimization; the preparation algorithms retain their existing CX-efficient construction.

Generator pruning is disabled by temporarily binding the preparation module's prefix-synthesis function to its existing implementation with eps=0. The threshold is also passed through recursive synthesis. No preparation-library source or default is changed.

The sampled sizes are 40, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 288, 320, 352, 384, 512, 640, 768, 1024. Representative measurements are:

| N | Uncolored CX | 2-colored CX | CX ratio | Uncolored depth | 2-colored depth | Depth ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 40 | 782 | 4847 | 6.198210 | 2906 | 4041 | 1.390571 |
| 80 | 2494 | 18239 | 7.313152 | 9821 | 14441 | 1.470421 |
| 160 | 7728 | 69633 | 9.010481 | 32525 | 54441 | 1.673820 |
| 320 | 24238 | 269663 | 11.125629 | 109849 | 211241 | 1.923012 |
| 384 | 32966 | 385847 | 11.704392 | 152349 | 302633 | 1.986446 |
| 512 | 53562 | 679723 | 12.690396 | 255973 | 534569 | 2.088380 |
| 640 | 78988 | 1056253 | 13.372322 | 386161 | 832041 | 2.154648 |
| 768 | 108716 | 1514909 | 13.934554 | 541249 | 1195049 | 2.207947 |
| 1024 | 180656 | 2678177 | 14.824733 | 925873 | 2117673 | 2.287218 |

All 38 measured unpruned CX counts agree with the nominal prefix-multiplexor, counter and color-stack counting expressions used in plots/cx_counts.py.

## Extrapolation methods

The orange curve repeats the same direct ratio model as for Motzkin:

$$R(N)=1+\frac{L-1}{1+B\log_2(N)/N+C/N}.$$

All three parameters are free, with equal weight for each ratio. The full-range fitted limits are 19.577637 for CX and 2.808713 for depth; RMS ratio residuals are 0.043119 and 0.014586. The nominal comparison lines do not constrain the fits.

The green curve fits the two costs independently, with no constant term:

$$G_i(N)=a_iN^2+b_iN\log_2(N)+c_iN,\qquad
R_{\mathrm{cost}}(\infty)=\frac{a_2}{a_1}.$$

These are ordinary least-squares fits with equal weight in resource units, using column scaling for conditioning. Their coefficients using all 19 points are:

| Resource | State | a | b | c | RMS cost residual |
|---|---|---:|---:|---:|---:|
| CX | uncolored | 0.125135381 | 7.518538288 | -26.830820202 | 67.084 |
| CX | 2-colored | 2.500015246 | 7.589552144 | -20.434887403 | 65.887 |
| Depth | uncolored | 0.747576147 | 20.769188650 | -68.898702288 | 148.722 |
| Depth | 2-colored | 2.000328369 | -0.194104541 | 21.651117017 | 6.782 |

The direct model restricts the finite-size corrections more strongly than independent cost fits. In particular, the two depths have different critical paths: direction synthesis dominates the uncolored circuit, while color-stack updates dominate the colored circuit. The independent fits allow different logarithmic corrections and give the more reliable depth extrapolation in this comparison.

## Fitting-range sensitivity

Each lower-cutoff fit includes all retained sizes through N=1024.

| Minimum N | Direct CX limit | Independent CX limit | Direct depth limit | Independent depth limit |
|---:|---:|---:|---:|---:|
| 40 | 19.577637 | 19.978484 | 2.808713 | 2.675752 |
| 64 | 19.854963 | 20.008141 | 2.695883 | 2.676274 |
| 96 | 19.815958 | 20.034360 | 2.647601 | 2.676827 |
| 128 | 20.020798 | 20.090149 | 2.642749 | 2.678858 |
| 160 | 19.873344 | 20.093415 | 2.632116 | 2.679602 |

Across these windows, independent CX and depth limits remain within 0.47% and 0.49% of their nominal references. This is consistency with those limits, rather than a proof from finite-size fitting alone.

Orange shading shows the span of direct ratio fits in their common range N>=160. It is a model-range diagnostic, not a statistical confidence interval.

Keeping the minimum at N=40 and changing the maximum gives:

| Maximum N | Direct CX limit | Direct depth limit |
|---:|---:|---:|
| 160 | 17.563029 | 23.775013 |
| 224 | 18.053936 | 6.113884 |
| 320 | 18.882180 | 3.791404 |
| 384 | 18.928229 | 3.372361 |
| 512 | 19.241053 | 3.124214 |
| 640 | 19.360939 | 2.957808 |
| 768 | 19.437218 | 2.872222 |
| 1024 | 19.577637 | 2.808713 |

The direct depth fit is especially unstable when only small sizes are available. Its all-point limit also differs appreciably from fits that exclude the smallest points.

## Nominal level-0 reference values

For N=2n, the additional colored CX cost is 38 floor(n^2/4)+32 ceil(n/2)-2n-15. Its leading coefficient is 19/8 in N units. The half-height direction multiplexors contribute N^2/8, while counter updates contribute O(N log N). Therefore,

$$C_1(N)=\frac18N^2+O(N\log N),\qquad
C_2(N)=\frac52N^2+O(N\log N),\qquad \frac{C_2}{C_1}\longrightarrow20.$$

For uncolored depth, a full multiplexor with v>=2 angles decomposes to v CX gates and v Ry rotations; each Ry becomes five serial basis gates. The reachable half-height profile sums to N^2/8+O(N), giving leading depth 6N^2/8=3N^2/4.

For colored depth, each stack update uses two controlled reversals. Their swaps share a control qubit and serialize in the decomposed circuit. A reversal containing r disjoint target pairs has depth 8r+8 in this basis. For a stack window of length L, the two reversals contain L+O(1) pairs and contribute a leading 8L to the serial stack path. The window lengths sum to N^2/4+O(N), giving leading depth 2N^2. The height-counter and direction work can overlap with the stack work across sites, so their depths are not added to that coefficient.

Thus the nominal comparison is

$$D_1(N)=\frac34N^2+O(N\log N),\qquad
D_2(N)=2N^2+O(N\log N),\qquad \frac{D_2}{D_1}\longrightarrow\frac83.$$

The reversal depths were directly checked for r=1,2,3,8,16,32,64. Stack-only circuits at N=40,80,160,320 have depths 4030,14430,54430,211230, respectively, only 11 below their full-circuit depths. Every one of the 19 measured full colored depths equals 2N^2+20N+41. This last identity is a checked finite-range observation, not an asserted exact expression for every even N. No constant term was added to the fits.

## Default-pruning control and reproduction

At N=40, default generator pruning eps=1e-10 changes none of the four resource values. At N=1024, both CX counts and the colored depth remain unchanged; the uncolored depth decreases from 925873 to 925803. This does not materially affect the comparison.

Run `.venv/Scripts/python.exe plots/unoptimized_ratios.py --family fredkin` to reuse the stored measurements and regenerate the fits and figures. The same shared script accepts `--family motzkin` for the previous analysis.

- plots/out/fredkin_cx_ratio_unoptimized.png
- plots/out/fredkin_depth_ratio_unoptimized.png
- plots/out/fredkin_unoptimized_ratios.json

The JSON stores every exact resource measurement, both fitting methods, coefficients, residuals and cutoff checks.
