# Asymptotic Motzkin routing overhead

For the current CX-optimized 2-colored Motzkin preparation, the preferred extrapolation is approximately **2.2 times the all-to-all CX count on a square grid** and **3.2 times on heavy hex**. The earlier extrapolation of approximately 3 and 4.2, based on sizes through N=36, was too high. The measured ratios peak around N=100 and then decrease.

These are empirical finite-limit estimates for this circuit and compiler. Model sensitivity suggests ranges of roughly **2.2–2.4 for the grid** and **3.0–3.4 for heavy hex** when using the large-size tail and independent gate-count fits. These ranges are not statistical confidence intervals or bounds on optimal routing.

## Measurements

The numerator is the optimized CX count after placement, routing, SWAP decomposition, and cancellation. The denominator is the optimized all-to-all CX count of the same original circuit. Both use Qiskit 2.5.0, basis CX/RZ/SX/X, optimization level 3, and exact synthesis. The all-to-all seed is 7. Placement and routing use SABRE, with the level-3 defaults of 20 layout trials, 20 swap trials, and four iterations. The plotted and fitted values are medians of five outer seeds through N=256 and three outer seeds at N=384 and 512.

The heavy-hex patch has the smallest odd distance d>=7 whose capacity (5d^2-2d-1)/2 accommodates the circuit. The grid side is ceil(sqrt(heavy-hex capacity)), giving similar physical capacities. Connectivity is bidirectional; initial placement is optimized; final logical-to-physical permutation is tracked without restoring the initial physical positions. Additional initially zero physical qubits may be used for routing. The largest circuits have 1,545 logical qubits, on a 1,849-qubit grid or a 1,795-qubit heavy-hex patch.

| N | All-to-all CX | Grid CX median | Grid factor | Heavy-hex CX median | Heavy-hex factor |
|---:|---:|---:|---:|---:|---:|
| 16 | 1,193 | 2,663 | 2.2322 | 3,677 | 3.0821 |
| 36 | 5,435 | 13,450 | 2.4747 | 18,643 | 3.4302 |
| 64 | 16,013 | 41,423 | 2.5868 | 59,290 | 3.7026 |
| 128 | 60,031 | 156,353 | 2.6045 | 228,457 | 3.8057 |
| 256 | 229,197 | 585,530 | 2.5547 | 831,533 | 3.6280 |
| 384 | 506,213 | 1,258,770 | 2.4866 | 1,796,220 | 3.5483 |
| 512 | 886,045 | 2,172,808 | 2.4523 | 3,066,109 | 3.4604 |

These are classical compilation experiments, not quantum-hardware executions or state-fidelity measurements. The methods follow the [Qiskit routing pipeline](https://quantum.cloud.ibm.com/docs/en/api/qiskit/transpiler), using its [grid and heavy-hex topology constructors](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.transpiler.CouplingMap).

## Tail extrapolation

Three finite-limit models were fitted by ordinary least squares with equal weights on the measured ratios:

1. L + a/sqrt(N).
2. L + a log2(N)/N.
3. L + a log2(N)/N + b/N.

The fitting cutoffs are N>=16, 36, 64, and 128. The preferred tail uses N>=128, giving six sizes. Its fitted limits are:

| Correction model | Grid limit L | Heavy-hex limit L |
|---|---:|---:|
| 1/sqrt(N) | 2.3026 | 3.1636 |
| log2(N)/N | 2.3948 | 3.3395 |
| log2(N)/N and 1/N | 2.2051 | 3.2294 |

For the grid, the logarithmic-plus-linear correction is preferred: it reproduces the peak and subsequent decline, has tail RMS residual 0.0069, and predicts the held-out N=384 and 512 ratios with RMS error 0.0049 when trained only on N=128–256. Its formula is

$$f_{\mathrm{grid}}(N)\approx2.2051+\frac{36.7991\log_2 N-206.0349}{N}.$$

For heavy hex, the simpler inverse-square-root correction gives a useful tail model, with RMS residual 0.0165 and held-out RMS error 0.0285:

$$f_{\mathrm{heavyhex}}(N)\approx3.1636+\frac{7.1889}{\sqrt N}.$$

These formulas are for N>=128; they do not describe the small-size rising part of the curve. Their limits are 2.2051 and 3.1636, respectively, motivating the rounded factors 2.2 and 3.2.

Non-saturating alternatives a+b log2(N) and a+b sqrt(N) were also fitted. On the large-size tail, their fitted slopes are negative, so they do not support increasing asymptotic overhead and are not physically sensible extrapolations to arbitrarily large N. Finite data do not prove convergence; the reported limiting factors assume that the finite-limit model family remains appropriate.

## Independent gate-count fits

The baseline and routed counts were independently fitted to a N^2 + b N log2(N) + c N, using least squares in count units. The ratios of their fitted leading quadratic coefficients are:

| Minimum N | Grid leading-coefficient ratio | Heavy-hex leading-coefficient ratio |
|---:|---:|---:|
| 36 | 2.2408 | 3.0490 |
| 64 | 2.2301 | 3.0116 |
| 128 | 2.2301 | 2.9647 |

This independently supports a grid factor near 2.2. Heavy hex is more model dependent: direct ratio fits give approximately 3.16–3.34, while these count fits give approximately 2.96–3.05. A rounded factor of 3.2 with model sensitivity of about 0.2 is more appropriate than quoting additional decimal places.

The factors cover CX count. Single-qubit pulses, schedule duration, memory errors, calibration-dependent placement, and native-gate differences require separate estimates.

## Reproduction and artifacts

Run from the project root with its venv:

```powershell
.venv/Scripts/python.exe plots/routing_overhead.py --sites 4 8 16 24 36 40 48 64 80 96 128 160 192 256 --seed-count 5 --measure-only
.venv/Scripts/python.exe plots/routing_overhead.py --sites 384 512 --seed-count 3 --measure-only
.venv/Scripts/python.exe plots/routing_overhead.py --analyze-only
```

The JSON cache records the source hash, compilation settings, graph capacities, individual seeded counts and runtimes, medians, model coefficients, fit-window diagnostics, held-out errors, and independent count fits. The figure shows the complete measured curve and the finite-limit tail extrapolations. Diamonds mark fitted limits. Shading shows the spread across finite-limit models with lower cutoffs 64 and 128; it is not a confidence interval.

- Source: `plots/routing_overhead.py`.
- Data and fits: `plots/out/routing_overhead.json`.
- Figure: `plots/out/routing_overhead.png`.

Representative N=4 routed circuits were checked against the target statevector after accounting for their final physical permutation, with ideal fidelity 1 to floating-point precision. Their CX instructions were checked to lie on coupling-map edges.
