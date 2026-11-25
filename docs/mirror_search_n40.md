# Mirror preparation search at N=40

The broader search found a construction that beats the original SG circuits on
both CX count and total circuit depth. The earlier amplification-only comparison
was insufficient to conclude that SG was the best available approach.

## Measured candidates

All entries use Qiskit 2.5.0, basis `cx/rz/sx/x`, optimization level 3,
`seed_transpiler=7`, and no connectivity restriction. Depth includes all gates.
The numbers are counts of the actual transpiled circuits, not asymptotic estimates.

| Construction | Motzkin CX | Motzkin depth | Fredkin CX | Fredkin depth |
| --- | ---: | ---: | ---: | ---: |
| Original SG | 1941 | 4500 | 642 | 1436 |
| Recursive exact amplification | 3816 | 5515 | 1758 | 3672 |
| Reverse generation, toward-zero branch first | 1460 | 3850 | 393 | 1088 |
| Reverse generation, away-from-zero branch first | 1464 | 3962 | 393 | 1002 |
| Reverse generation, activity encoding | 1409 | 3889 | — | — |
| Canonical MPS, one-site isometries | 7524 | 39157 | 759 | 2854 |
| Canonical MPS, two-site isometries | 16116 | 90986 | 947 | 3924 |

The selected Motzkin CX target reduces CX count by 27.4% and depth by 13.6%.
The Motzkin depth target instead reduces CX count by 24.8% and depth by 14.4%.
The Fredkin circuit reduces CX count by 38.8% and depth by 30.2%.
Both new families use only the physical data qubits: 80 for Motzkin and 40 for
Fredkin, compared with SG's 85 and 44.

The MPS candidates were implemented, not just estimated: height tensors were
right-canonicalized by SVD, retaining singular values above a relative
`1e-13` threshold, then emitted as Qiskit
[Isometry instructions](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.Isometry).
Both one-site and two-site blocks were synthesized. Their generic decomposition
overhead outweighs the smaller bond dimensions in this experiment. This does
not rule out a more specialized MPS synthesis.

Run `.venv/Scripts/python.exe plots/mirror_candidates.py` to reproduce the full
table. [CSV](../plots/out/mirror_candidates.csv) and
[compiler settings](../plots/out/mirror_candidates.json) are saved alongside it.

## Why backward generation helps

Write $N=2n$, and let $C_{r,h}$ count nonnegative length-$r$ prefixes ending at
height $h$. Put $A_n=\sum_h C_{n,h}$. First prepare the binary midpoint-height
register in

$$\sum_h\sqrt{C_{n,h}/A_n}\,|h\rangle.$$

Then generate sites $n-1,n-2,\ldots,0$. Given the height $h$ after $r$ sites,
choose the original physical step $s$ with probability

$$P(s\mid r,h)=\frac{C_{r-1,h-s}}{C_{r,h}},$$

and replace the register by $h-s$. Negative predecessor heights have zero
weight. At the end the register is necessarily zero. The amplitude of each
valid left half telescopes to

$$\sqrt{\frac{C_{n,h_n}}{A_n}}
  \prod_{r=1}^{n}\sqrt{\frac{C_{r-1,h_{r-1}}}{C_{r,h_r}}}
  =\frac1{\sqrt{A_n}}.$$

Finally, copy the reflection into the right half. Its qubits previously held
the counter and carries, so the preparation is ancilla-free. Unlike the original
SG construction, the reflected half needs no counter updates: generation has
already emptied the counter. This saves a full height-update pass at the cost
of preparing a small midpoint register.

This still emits individual sites, but in reverse order. Intermediate states
do not satisfy the requested left-to-right $m$-prefix condition. The method is
therefore unrestricted under the definition used for this project.

For Motzkin, temporarily storing an activity bit and an up flag makes the
counter update cheaper. Converting back to the physical up/down encoding after
each update gives the lowest measured CX count. Keeping the physical encoding
throughout gives slightly lower depth. For Fredkin, exchanging the two branch
labels leaves the CX count unchanged but lowers depth.

The reverse construction retains quadratic unpruned gate scaling. It was
selected for its measured cost at $N=40$, replacing asymptotic scaling as the
optimization criterion. The amplified implementation is retained as a separate
candidate with its previously established $O(N\log N)$ bound.

## Other directions considered

- **Independent mirrored pairs with filtering.** Independent pairs prepare the
  negative mirror exactly. Nonnegativity must still be enforced for the regular
  mirror; the implemented exact-amplification route pays too much for that at
  this size. This candidate was measured above.
- **Dicke/bridge preparation followed by a bijection.** Fredkin's $n$-site
  meander count is $\binom n{\lfloor n/2\rfloor}$, suggesting a fixed-weight
  input followed by a reversible bridge-to-meander transformation. The
  [deterministic Dicke construction of Bärtschi and Eidenbenz](https://arxiv.org/abs/1904.07358)
  supplies an $O(nk)$-gate, $O(n)$-depth starting point. The additional reversible
  path transformation and cleanup must also be costed. This direction was
  screened conceptually and through the literature, not implemented or ruled
  out numerically; it remains a possible further improvement.
- **Dropping rare paths or high-height sectors.** At $n=20$, Motzkin has
  741365049 equally weighted left halves and Fredkin has 184756. Deleting even
  one complete target word gives infidelity at least $1/A_n$, respectively
  $1.35\times10^{-9}$ and $5.41\times10^{-6}$. Therefore truncating any nonempty
  path sector cannot meet the $10^{-10}$ tolerance here. Small continuous
  amplitude errors or Schmidt-mode truncation are different possibilities;
  this argument does not exclude them.

## Validation and access

The production reverse circuits are checked against every statevector amplitude
for $N=2,4,6,8$, including both Motzkin encodings. The $N=6$ circuits are also
checked after native-basis transpilation. At $N=40$, a dynamic contraction sums
the amplitudes of all target paths using the effective emitted multiplexor
angles and a statevector of the small midpoint preparation. Its logical-state
infidelity is below $10^{-10}$ for each selected variant. This avoids claiming
an eighty-qubit dense simulation. Existing arithmetic tests check the counter
primitives and their phase-clean workspace restoration.

The experimental MPS and alternative branch-order circuits were separately
checked against full target states at $N=4,6,8$, allowing an irrelevant global
phase. They were not subjected to an eighty-qubit statevector simulation.

```python
from spin_chain_state_prep.limbo.mirror import get_mirror_prep

motzkin_cx = get_mirror_prep("motzkin", optimization_target="cx").prepare(40)
motzkin_depth = get_mirror_prep("motzkin", optimization_target="depth").prepare(40)
fredkin = get_mirror_prep("fredkin").prepare(40)
original_sg = get_mirror_prep("fredkin", sequential=True).prepare(40)
```

The explicit `OneColorMotzkinMirrorPrep` and `OneColorFredkinMirrorPrep` classes
retain the amplification construction. The factory defaults select the reverse
construction based on the $N=40$ comparison; they do not claim to minimize cost
at every other chain length. Comparison plots that select the best available
resource still include SG among their candidates.
