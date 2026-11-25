# Unoptimized Motzkin CX and depth ratios

This repeats the large-N comparison for uniform uncolored and 2-colored Motzkin SG circuits, using Qiskit optimization level 0.

The CX results agree closely with the nominal leading ratio 13/3 = 4.333333: the repeated direct ratio fit gives 4.309070, while independent cost fits give 4.325848.

The level-0 depth comparison has a different nominal limit from the earlier level-3 estimate of 2. Nominal gate-depth counting gives leading depths 4.5N^2 and 8.5N^2, hence a ratio 17/9 = 1.888889. Independent depth fits give 1.890288.

## Decomposition settings and measurements

Both preparations are unchanged: OneColorMotzkinDepthPrep and MotzkinCXPrep. The circuit construction is already designed for efficient CX usage; level 0 disables Qiskit transpiler optimization.

The main measurements additionally disable generator angle pruning, eps=0, to match the nominal unpruned analytical counting assumptions. This is scoped to the plotting process by temporarily binding the preparation module's prefix-synthesis function to the existing implementation with eps=0. Recursive synthesis passes that threshold to the full multiplexors. No preparation-library source or default setting is changed.

The basis is cx/rz/sx/x, Qiskit version 2.5.0, and seed 7. All 19 sizes are directly prepared and transpiled for both states; none of these resource values are inferred from an optimized circuit.

The fitted sizes are 40, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 288, 320, 352, 384, 512, 640, 768, 1024.

| N | Uncolored CX | 2-colored CX | CX ratio | Uncolored depth | 2-colored depth | Depth ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 40 | 2723 | 6679 | 2.452809 | 10404 | 13094 | 1.258554 |
| 80 | 8649 | 24565 | 2.840213 | 37128 | 53134 | 1.431103 |
| 160 | 28607 | 92443 | 3.231482 | 135488 | 214814 | 1.585484 |
| 320 | 99201 | 354877 | 3.577353 | 508746 | 864574 | 1.699422 |
| 384 | 138721 | 506973 | 3.654623 | 723436 | 1246334 | 1.722798 |
| 512 | 236481 | 891325 | 3.769119 | 1264473 | 2218750 | 1.754684 |
| 640 | 359375 | 1382731 | 3.847599 | 1954032 | 3469694 | 1.775659 |
| 768 | 507523 | 1981311 | 3.903884 | 2791842 | 4999166 | 1.790634 |
| 1024 | 878183 | 3498595 | 3.983902 | 4911253 | 8893694 | 1.810881 |

Depth is Qiskit's circuit depth after translation to the stated basis, including single-qubit gates.

All 38 unpruned CX counts agree with the nominal counting expressions, evaluated using the prefix-cost and counter-cost helpers from plots/cx_counts.py.

## Two extrapolation methods

The orange curve repeats the previous three-parameter direct ratio model:

$$R(N)=1+\frac{L-1}{1+B\log_2(N)/N+C/N}.$$

All parameters are free, with equal weight for each measured ratio. Its infinite-size extrapolation is L. The comparison values are only horizontal lines; they do not constrain either fit.

The green curve fits each resource cost independently:

$$G_i(N)=a_iN^2+b_iN\log_2(N)+c_iN.$$

There is no constant term. These are separate ordinary least-squares fits with equal weight in gate-count or circuit-depth units. Column scaling improves numerical conditioning without changing the objective. The ratio of these fits is

$$R_{\mathrm{cost}}(N)=\frac{a_2+b_2\log_2(N)/N+c_2/N}{a_1+b_1\log_2(N)/N+c_1/N},\qquad
R_{\mathrm{cost}}(\infty)=\frac{a_2}{a_1}.$$

The direct ratio model assumes mainly shared lower-order costs. That works better for CX counts than for depths: the colored depth is dominated by the color-stack path, while the uncolored depth is dominated by the direction-rotation path. The independent cost fits allow their logarithmic terms to differ and therefore provide the better depth extrapolation.

With all 19 points, the independent cost coefficients are:

| Resource | State | a | b | c | RMS cost residual |
|---|---|---:|---:|---:|---:|
| cx | uncolored | 0.751678312 | 10.917198621 | -21.246990565 | 48.200 |
| cx | colored | 3.251646276 | 10.936135649 | -22.408075152 | 47.859 |
| depth | uncolored | 4.497744530 | 23.801950957 | -47.449355338 | 118.804 |
| depth | colored | 8.502034288 | -1.202501304 | -8.771128723 | 42.017 |

The direct model gives L=4.309070226 for CX and L=1.844860341 for depth. Its RMS ratio residuals are 0.003572 and 0.004545, respectively.

## Fitting-range sensitivity

Each lower-cutoff fit includes all retained points through N=1024.

| Minimum N | Direct CX limit | Independent CX limit | Direct depth limit | Independent depth limit |
|---:|---:|---:|---:|---:|
| 40 | 4.309070 | 4.325848 | 1.844860 | 1.890288 |
| 64 | 4.321831 | 4.326622 | 1.856441 | 1.890257 |
| 96 | 4.317358 | 4.327034 | 1.869741 | 1.890475 |
| 128 | 4.327733 | 4.328626 | 1.871627 | 1.890502 |
| 160 | 4.324431 | 4.328583 | 1.875721 | 1.890793 |

The independent CX estimates differ from 13/3 by less than 0.18%, and the independent depth estimates differ from 17/9 by less than 0.11%.

The plots show both extrapolations. Orange shading shows the range between direct-ratio fits with the five lower cutoffs, restricted to their common range N>=160. It is a fitting-range diagnostic, not a statistical confidence interval. Deterministic circuit costs have systematic finite-size model errors.

The repeated direct fit also checks upper cutoffs, keeping the minimum at 40:

| Maximum N | Direct CX limit | Direct depth limit |
|---:|---:|---:|
| 160 | 4.251236 | 1.719606 |
| 224 | 4.254920 | 1.756092 |
| 320 | 4.287229 | 1.786448 |
| 384 | 4.289910 | 1.800927 |
| 512 | 4.295727 | 1.814627 |
| 640 | 4.301613 | 1.826839 |
| 768 | 4.304946 | 1.835836 |
| 1024 | 4.309070 | 1.844860 |

## Nominal leading terms and depth reference

The nominal CX counting is unchanged:

$$C_1(N)=\frac34N^2+O(N\log N),\qquad
C_2(N)=\frac{13}{4}N^2+O(N\log N).$$

The extra color-stack count is 10 floor(N^2/4)-N-4, with leading coefficient 5/2.

For depth, a full multiplexor with v angles has v CX gates and v Ry rotations. At level 0, each Ry is translated to five serial basis gates, so its depth is 6v. Three direction multiplexor contributions per site, summed over the triangular reachable-height profile, give the nominal uncolored leading depth 9N^2/2.

The relative-phase controlled swap in the color stack has level-0 depth 17 and five CX gates. Its overlapping neighboring stack wires serialize the swap chain. The combined push and pop lengths sum to N^2/2 + O(N). This stack path dominates the colored depth, giving leading depth 17N^2/2. The height and color work can overlap across sites, so their individual depths are not simply added.

The primitive depth values were directly checked in the same basis: full multiplexors with 8,16,32 angles have depths 48,96,192, and the relative-phase controlled swap has depth 17.

Thus the level-0 depth reference is

$$\frac{D_2(N)}{D_1(N)}\longrightarrow\frac{17/2}{9/2}=\frac{17}{9},$$

rather than the earlier level-3 estimate of 2. Depth coefficients depend on the basis decomposition and optimizer.

As a numerical structural check, every measured unpruned colored depth in this even-N sample equals 17N^2/2 - 19N + 254. This identity is a checked finite-range observation, not an asserted exact expression for all N, and no constant term was added to the fits.

## Default-pruning control

At N=40, default pruning eps=1e-10 produces the same four resource values as eps=0.

At N=1024:

| Construction | Uncolored CX | 2-colored CX | Uncolored depth | 2-colored depth |
|---|---:|---:|---:|---:|
| Unpruned | 878183 | 3498595 | 4911253 | 8893694 |
| Default generator pruning | 877975 | 3498379 | 4901185 | 8893694 |

The uncolored CX reduction is 208 gates, and its depth reduction is 10068. The colored depth is unchanged because its critical color-stack path is unaffected. These differences are much smaller than the additional level-3 optimization effects seen in the earlier comparison.

## Reproduction and outputs

Run `.venv/Scripts/python.exe plots/unoptimized_ratios.py --family motzkin` to reuse the stored measurements and regenerate both figures and all fits.

- plots/out/motzkin_cx_ratio_unoptimized.png
- plots/out/motzkin_depth_ratio_unoptimized.png
- plots/out/motzkin_unoptimized_ratios.json

The JSON stores exact resource values, pruning settings, both fitting methods, residuals and cutoff checks. Existing optimization-level-3 measurements and figures are preserved.

