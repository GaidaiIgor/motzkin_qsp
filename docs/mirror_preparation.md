# Exact amplification alternative for mirror preparation

`OneColorMotzkinMirrorPrep` and `OneColorFredkinMirrorPrep` prepare the left half
by recursive exact amplitude amplification, then copy its reflection. They remain
available explicitly, but are no longer the factory defaults: the
[comparison at N=40](mirror_search_n40.md) found backward generation cheaper.
`get_mirror_prep(family)` now selects that construction; `sequential=True` selects
the original preparation with correct target prefix statistics after every site.

Let the full chain length be $N=2n$. The amplified circuits have $O(N\log N)$ CX count
and depth, and use exactly $2N$ qubits for Motzkin and $N$ for Fredkin once the
right half is large enough to hold the workspace (both do so for $N\ge64$).
Shorter chains add at most five qubits. Every extra work qubit finishes in zero,
and borrowed right-half qubits are cleared before the reflected copy.
The resource model allows arbitrary single-qubit rotations and all-to-all CX
connectivity, as in the existing resource reports. Rotation synthesis into a
finite fault-tolerant gate set and hardware routing are not included.

The independent-pair negative-mirror construction does not directly prepare this
state: nonnegativity correlates the left-half sites. These circuits enforce that
condition coherently, with no measurements, resets, rejection, or postselection.
The mathematical preparation is exact; numerical gate angles use floating point.

## One exact amplification step

Write $a_n$ for the number of length-$n$ nonnegative, freely ending walks, and
$b$ for the alphabet size (2 for Fredkin, 3 for Motzkin). Set $m=\lfloor n/4\rfloor$.
Recursively prepare the uniform valid prefix of length $m$, and independently
prepare each remaining site. Every allowed extension then has the same amplitude.
Its probability of remaining nonnegative through site $n$ is exactly

$$p=\frac{a_n}{a_m b^{n-m}}.$$

Prepare an extra qubit with probability $1/(4p)$ of being one, and define success
as a nonnegative walk with that qubit one. The combined success probability is
exactly $1/4=\sin^2(\pi/6)$. One Grover iteration rotates its angle to
$3\pi/6=\pi/2$, eliminating every unsuccessful component. Flip the now-certain
extra qubit back to zero. A global phase correction makes every surviving
amplitude positive, including through the recursive calls.
The reflection about zero includes every descendant dilution qubit: inverting
the smaller preparation can populate those qubits even though they are clean
after its forward preparation on zero input. The scan workspace stays clean
for arbitrary data and dilution inputs, so it can be excluded from that reflection.

This is the dilution method for exact amplitude amplification with known success
probability, applied recursively to nested nonnegativity conditions.
See [Brassard, Høyer, Mosca and Tapp, Theorem 4](https://arxiv.org/abs/quant-ph/0005055).

## Why the dilution probability is valid

Let $q_n=a_n/b^n$. For Fredkin,
$a_n=\binom{n}{\lfloor n/2\rfloor}$. Its survival ratio $q_n/q_{n-1}$ is 1
at even $n$ and $n/(n+1)$ at odd $n$.

For Motzkin, choosing the nonflat positions gives

$$a_n=\sum_{k=0}^n\binom nk\binom{k}{\lfloor k/2\rfloor}.$$

Equivalently, its generating function is
$\bigl(\sqrt{(1+x)/(1-3x)}-1\bigr)/(2x)$, giving $a_0=1$, $a_1=2$ and

$$ (n+1)a_n=2(n+1)a_{n-1}+3(n-1)a_{n-2}. $$

The implementation uses this integer recurrence. For $n\ge2$, it implies
$(n+1)q_n=2(n+1)q_{n-1}/3+(n-1)q_{n-2}/3$.
Survival probabilities decrease with length, so this is at least
$nq_{n-1}$. The same inequality holds at $n=1$.
Thus both families satisfy

$$p=\frac{q_n}{q_m}\ge\prod_{j=m+1}^n\frac{j}{j+1}
=\frac{m+1}{n+1}\ge\frac14.$$

## Circuit cost

The validity oracle scans the steps with a signed binary height counter. It
copies prefix signs into separate borrowed right-half qubits, flips the
phase iff every sign is zero and the dilution qubit is one, then reverses the
scan. Fredkin stores $\lfloor h/2\rfloor$, whose sign matches that of $h$, and
needs only one controlled counter step per site. Its first crossing below zero
must occur at an odd prefix, so it only needs $\lceil n/2\rceil$ sign flags.
Motzkin uses $n$ sign flags and the existing shared increment: complementing the
counter on down steps lets one conditional increment handle both directions.

Each scan costs $O(n\log n)$ CX gates. The wide reflections use Qiskit's
[two-clean-ancilla MCX synthesis](https://quantum.cloud.ibm.com/docs/en/api/qiskit/synthesis#synth_mcx_2_clean_kg24),
whose CX count is linear in its number of controls. Explicit synthesis prevents
an ancilla-free quadratic decomposition from spoiling the bound.

There are three calls to the smaller preparation: in the initial state, its
inverse reflection, and its forward reflection. Therefore

$$T(n)=3T(\lfloor n/4\rfloor)+O(n\log n)=O(n\log n).$$

The final reflected copy costs only $O(N)$ CX gates. The height counter, carry
scratch and recursion's dilution qubits need $O(\log N)$ qubits beyond the flags.
The unused right-half capacity is $n$ qubits for Motzkin and $\lfloor n/2\rfloor$
for Fredkin, so it eventually holds every work register.
This improves the quadratic unpruned angle-table construction asymptotically;
it is not a claim of optimality, and its larger overhead can lose at small $N$.

For a reproducible check before optimization, Qiskit 2.5.0 synthesis into
`["cx", "u"]` at optimization level 0 gives:

| Sites | Motzkin CX | Fredkin CX | Motzkin qubits | Fredkin qubits |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 8,350 | 4,267 | 128 | 64 |
| 256 | 47,968 | 26,919 | 512 | 256 |
| 1024 | 253,996 | 151,553 | 2048 | 1024 |

These counts measure emitted circuits without relying on rotation pruning or
expensive optimization passes; the asymptotic conclusion follows from the
recurrence rather than a fitted exponent.

The accepted approximation criterion is overall infidelity $1-F\le10^{-10}$.
The existing SG multiplexor's rotation pruning is therefore acceptable whenever
the resulting state meets this criterion. A local angle cutoff alone does not
bound the overall infidelity, and its measured costs can depart from the
unpruned quadratic count. The new construction does not prune branches or
rotations and needs no approximation to obtain its $O(N\log N)$ bound.
