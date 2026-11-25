# Exact CX counting for uniform SG circuits

This derivation covers the uncolored and 2-colored **uniform** Motzkin and Fredkin SG implementations used in `plots/main_states.py`:
`OneColorMotzkinDepthPrep`, `MotzkinCXPrep`, `OneColorFredkinDepthPrep`, and `FredkinAncillaPrep`.
It counts CX gates after decomposing the constructed circuit into `cx, rz, sx, x`, **before optimizer cancellations**.
The plots use Qiskit optimization level 3. Their counts are reported separately below; the construction formulas are not formulas for that optimizer's output.

## 1. Exact expressions, including angle pruning

Let $h_m=\min(m,N-m)$, $r_m=N-m$, and $\ell(x)=\operatorname{bit\_length}(x)$, with $\ell(0)=0$.
The controlled-counter cost is

$$K(k)=\begin{cases}0&k=0,\\1&k=1,\\7&k=2,\\7k-6&k\ge3.\end{cases}$$

For Motzkin, let $b_m=\ell(h_m+\mathbf1_{2(m+1)\le N})$ and

$$B_M(N)=2+\sum_{m=0}^{N-2}\left[2\mathbf1_{m>0}+2b_m+2+K(b_m)\right].$$

For Fredkin, $N$ is even. Let

$$a_m=\begin{cases}\ell(\lfloor h_m/2\rfloor)&m\text{ even},\\
\ell(\lfloor h_{m+1}/2\rfloor)&m\text{ odd},\end{cases}\qquad B_F(N)=\sum_{m=0}^{N-2}K(a_m).$$

Write $R(v)$ for the exact CX count of prefix-multiplexor synthesis on the angle vector $v$, defined in Section 4.
For $c\in\{1,2\}$, define the Motzkin completion count by the ballot theorem:

$$W_c(r,h)=\sum_{j=0}^{\lfloor(r-h)/2\rfloor}\binom r{2j+h}c^j
\left[\binom{2j+h}j-\binom{2j+h}{j-1}\right],\qquad \binom L{-1}=0.$$

An empty sum is zero. The choice of $2j+h$ nonflat positions contributes the first binomial; the bracket counts nonnegative walks from height $h$ to zero; $c^j$ colors the newly opened pairs. Previously open pairs have fixed colors.

For each $m=0,\ldots,N-2$ and $h=0,\ldots,h_m$, the Motzkin angle vectors are

$$u^{(c)}_{m,h}=2\arcsin\sqrt{\frac{cW_c(r_m-1,h+1)}{W_c(r_m,h)}},$$

$$d^{(c)}_{m,h}=\begin{cases}0&h=0,\\
2\arcsin\sqrt{\frac{W_c(r_m-1,h-1)}{W_c(r_m-1,h)+W_c(r_m-1,h-1)}}&h>0.\end{cases}$$

Define $U_{M,c}(N)=\sum_{m=0}^{N-2}[R(u_m^{(c)})+2R(d_m^{(c)}/2)]$.
For Fredkin, define $f_{m,h}=2\arcsin\sqrt{(h+2)(r_m-h)/(2r_m(h+1))}$ and retain only $h\equiv m\pmod2$.
Then $U_F(N)=\sum_{m=0}^{N-2}R(f_m)$.
The Fredkin up probability is independent of $c$: all Dyck words have $N/2$ pairs, so coloring multiplies every word's weight equally.

The four complete counting expressions are

$$\boxed{C_{M,1}(N)=B_M(N)+U_{M,1}(N)}$$

$$\boxed{C_{M,2}(N)=B_M(N)+U_{M,2}(N)+10\left\lfloor\frac{N^2}{4}\right\rfloor-N-4}$$

$$\boxed{C_{F,1}(2n)=B_F(2n)+U_F(2n)}$$

$$\boxed{C_{F,2}(2n)=B_F(2n)+U_F(2n)+38\left\lfloor\frac{n^2}{4}\right\rfloor+32\left\lceil\frac n2\right\rceil-2n-15}.$$

The Motzkin expressions above apply for $N\ge2$; both Motzkin counts are zero at $N=1$.
These are finite analytical sums, with every angle specified combinatorially. They require no circuit construction, transpilation, or fitting.
For the implemented floating-point pruning policy, evaluate the angle operations and Walsh transform with the same arithmetic and threshold as the source.

## 2. Simpler angle-independent structural expressions

The nominal prefix-multiplexor count is

$$P(1)=0,\qquad P(v)=\min\{2^k,\;2^{k-1}+2+P(v-2^{k-1})\},\qquad k=\lceil\log_2v\rceil,\quad v\ge2.$$

For a power of two this gives $P(2^k)=2^k$, $k\ge1$.
The full Gray-code construction costs $2^k$ CXs; splitting the table costs $2^{k-1}$ for the lower-control mean, two sandwich CXs, and the recursive remainder.
This is an exact count for the synthesis pattern with all nominal rotations retained. Pruning may lower it, in which case Section 1 applies instead.

An equivalent nonrecursive expression is available. Let $Q(r)=0$ for $r\le1$ and $Q(r)=2^{\lceil\log_2r\rceil}$ otherwise. With $r_t=v\bmod2^t$,

$$P(v)=\min_{0\le t\le\ell(v)}\left[v-r_t+2\operatorname{popcount}(v\!\gg\!t)+Q(r_t)\right].$$

Each candidate peels off the one-bits above position $t$, paying their value plus two sandwich CXs per bit, then completes the remaining prefix with a full multiplexor.
Candidates that peel past a terminal power-of-two prefix have strictly higher cost and do not change the minimum.
The expression also agrees with the synthesis recurrence for every prefix size from 1 through 10000.

For all numerically checked sizes, pruning leaves these nominal CX counts unchanged. Thus the following much simpler expressions also match every checked circuit:

$$C_{M,1}^{\rm nominal}(N)=B_M(N)+3\sum_{m=0}^{N-2}P(h_m+1),$$

$$C_{M,2}^{\rm nominal}(N)=C_{M,1}^{\rm nominal}(N)+10\lfloor N^2/4\rfloor-N-4,$$

$$C_{F,1}^{\rm nominal}(2n)=B_F(2n)+\sum_{m=0}^{2n-2}P(\lfloor h_m/2\rfloor+1),$$

$$C_{F,2}^{\rm nominal}(2n)=C_{F,1}^{\rm nominal}(2n)+38\lfloor n^2/4\rfloor+32\lceil n/2\rceil-2n-15.$$

There are further exact simplifications of the counter terms. For $w\ge1$, define

$$J_w(x)=\max\{0,\min(x,2^w-1)-2^{w-1}+1\},\qquad
S_M(x)=\sum_{w=1}^{\ell(x)}J_w(x)[2w+2+K(w)],\quad S_F(x)=\sum_{w=1}^{\ell(x)}J_w(x)K(w).$$

With $n=\lfloor N/2\rfloor$, $e=N\bmod2$,

$$B_M(N)=2S_M(n)+e[2\ell(n)+2+K(\ell(n))]+2N-7.$$

For Fredkin, with $N=2n$, $q=\lfloor n/2\rfloor$, and $d=n\bmod2$,

$$B_F(2n)=4S_F(q)-2(1-d)K(\ell(q)).$$

If $A(x)=\sum_{v=1}^{x}P(v)$, the nominal rotation sums can also be evaluated as

$$U_M^{\rm nominal}(N)=6A(n+1)-6-3(1-e)P(n+1),\qquad
U_F^{\rm nominal}(2n)=4A(q+1)-(3-2d)P(q+1).$$

These floor, binary-width and recurrence terms are why the exact structural counts are not single quadratic polynomials in $N$.

## 3. Gate-count proof of the remaining terms

Elementary decomposition costs are CH: 1 CX; CCX: 6; relative-phase CCX: 3; SWAP: 3; CSWAP: 8; relative-phase CSWAP: 5.
CH requires one CX because a single-qubit basis change conjugates X into H.

A $k\ge3$ carry-chain step uses $2(k-1)$ relative-phase CCX gates and $k$ CX gates, hence $6(k-1)+k=7k-6$.
For $k=2$, the code uses a conventional CCX and a CX, costing 7. For $k=1$ it uses one CX.
The layouts supply the required carries whenever $k\ge3$; future data qubits provide the temporary workspace.

At Motzkin site $m$, the counter is complemented twice, costing $2b_m$; the step-enable sandwich costs two CXs; the controlled step costs $K(b_m)$.
The down-angle sandwich contributes another two CXs for $m>0$. Finalization contributes two CXs.
This gives $B_M$ exactly. Each Fredkin site needs only one controlled half-height step, giving $B_F$.

The colored Motzkin stage costs

$$1+\underbrace{5(h_{m+1}-1)+3}_{\text{push}}+\underbrace{5h_m}_{\text{pop}}
=5(h_m+h_{m+1})-1.$$

The pop expression also holds at $h_m=0$, where the stage is absent.
Since $\sum_{m=1}^{N-1}h_m=\lfloor N^2/4\rfloor$, summing over the $N-1$ prepared sites gives $10\lfloor N^2/4\rfloor-N-4$.

For colored Fredkin, the stack-window lengths are $1,2,\ldots,n,n,n-1,\ldots,2$.
A window of length $L$ costs

$$g(L)=1+3\lfloor L/2\rfloor+8\lfloor(L-1)/2\rfloor+8\lfloor(L+1)/2\rfloor+6
=19\lfloor L/2\rfloor+16(L\bmod2)-1.$$

Thus the total is $2\sum_{L=1}^{n}g(L)-g(1)$, which reduces to $38\lfloor n^2/4\rfloor+32\lceil n/2\rceil-2n-15$.

## 4. Exact angle-dependent multiplexor count

The generator uses $\epsilon=10^{-10}$. For a full vector $v$ of length $2^k$, compute its normalized Walsh coefficients

$$\widehat v_p=2^{-k}\sum_{j=0}^{2^k-1}(-1)^{\operatorname{popcount}(p\mathbin{\&}j)}v_j.$$

Retain the masks $p_i$ with $|\widehat v_{p_i}|\ge\epsilon$, ordered by the Gray sequence $g_j=j\oplus(j\!\gg\!1)$.
With an initial and final mask zero, the full-vector count is

$$T(v)=\sum_{i=0}^{s}\operatorname{popcount}(p_i\oplus p_{i+1}),\qquad p_0=p_{s+1}=0.$$

For a reachable prefix $v$, return $R(v)=0$ if $\max|v|<\epsilon$ or the vector has length one.
Otherwise let $k=\lceil\log_2|v|\rceil$, $H=2^{k-1}$, $l=v[:H]$, $u=v[H:]$, and $\delta=(l[:|u|]-u)/2$.

- If $\max|\delta|<\epsilon$, return $R(l)$ and duplicate its effective angle table.
- If $2H\le H+2+P(|u|)$, return $T(v\text{ padded with zeros to length }2H)$; the effective table is that padded vector.
- Otherwise synthesize $\delta$ recursively, extending its effective table $E(\delta)$ to $H$ entries by duplicating unused-control halves. Set $\mu=l-E(\delta)$ and return $T(\mu)+2+R(\delta)$. The effective table is $(\mu+E(\delta),\mu-E(\delta))$.

An all-zero table has an all-zero effective table; a one-entry table is extended by repeating that entry.
This counts every emitted CX, including the final parity restoration. It handles coefficient pruning without assuming that nonzero angles imply nonzero Walsh coefficients.

## 5. Numerical verification

The checker independently builds the Motzkin angles from the ballot formula and the Fredkin angles from the closed conditional probability.
It evaluates the counting expressions without constructing circuits, then checks against Qiskit basis decomposition at optimization level 0.
All 132 comparisons passed: Motzkin $N=1,\ldots,40$, Fredkin $N=2,4,\ldots,40$, and all four states at $N=64,80,128$.
The nominal formulas also agree at every checked size. This numerical agreement does not establish that the pruning correction vanishes for arbitrarily large $N$.

| N | M uncolored | M 2-colored | F uncolored | F 2-colored |
|---:|---:|---:|---:|---:|
| 16 | 599 | 1219 | 136 | 841 |
| 40 | 2723 | 6679 | 782 | 4847 |
| 80 | 8649 | 24565 | 2494 | 18239 |
| 128 | 19341 | 60169 | 5318 | 45111 |

Each table entry is both the analytical result and the directly decomposed circuit count.
For comparison, Qiskit 2.5.0, optimization level 3, seed 7, gives:

| N | M uncolored | M 2-colored | F uncolored | F 2-colored |
|---:|---:|---:|---:|---:|
| 16 | 591 | 1193 | 124 | 671 |
| 40 | 2715 | 6629 | 769 | 3836 |
| 80 | 8641 | 24475 | 2480 | 14227 |
| 128 | 19333 | 60031 | 5303 | 34858 |

These are numerical optimizer results, not rigorously derived analytical formulas. In particular, optimizer savings for colored Fredkin are substantial.
Run `.venv/Scripts/python.exe plots/cx_counts.py` to reproduce the verification and regenerate `plots/out/cx_counts.json`.
