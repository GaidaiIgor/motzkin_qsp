"""
motzkin_circuit.py
==================

Rotation angles for sequential preparation of the s-colored Motzkin state, plus
a small *idealized* statevector reference simulator used to validate the
construction at small n.

What this module is for
-----------------------
The function `angles(n, s)` is the workhorse imported by the real circuit
builders (motzkin_n8_circuit.py, capped.py).  It turns the suffix counts
A[(l,h)] (see motzkin_core.build_A) into the two families of single-qubit
R_y angles that drive the per-site state machine:

    theta1[(i, h)]  - angle of the R_y on the "is there a step?" qubit A_i,
                      conditioned on the incoming height h.  It sets
                          P(step) = p_up + p_down,   P(flat) = p_flat.
    theta2[(i, h)]  - angle of the R_y on the "is it a down step?" qubit B_i,
                      conditioned on (height h, A_i = 1).  It sets
                          P(down | step) = p_down / (p_up + p_down).

Here p_flat, p_up, p_down are the conditional move probabilities at site i and
height h derived from the suffix counts:

    p_flat = A[(l-1, h  )] / A[(l, h)]
    p_up   = s * A[(l-1, h+1)] / A[(l, h)]   (summed over the s up-colors)
    p_down = A[(l-1, h-1)] / A[(l, h)]       (h > 0; color forced by LIFO)

with l = n - i the remaining suffix length.  Because p_flat + p_up + p_down = 1
by the suffix recursion, the two R_y rotations above realize the correct
three-way branching (flat / up / down) using a binary decision tree:

    A_i :  flat   vs   step          (angle theta1)
    B_i :  up     vs   down          (angle theta2, only when A_i = 1)

The up-color (a free 2-way choice for s=2) and the down-color (forced) are
handled by the circuit, not by these angles.

The amplitude (not probability) interpretation: an R_y(theta) with
P(1) = sin^2(theta/2) is built with theta = 2*atan2(sqrt(P1), sqrt(P0)).  The
products of the resulting sqrt-amplitudes telescope through the suffix counts so
that every colored walk ends with amplitude 1/sqrt(A[(n,0)]) = 1/sqrt(N), i.e.
the uniform ground state.

Reference simulator
-------------------
`Sim` is a tiny exact statevector simulator with *idealized* controlled gates
(controlled-R_y, controlled-Hadamard, multi-controlled-X / addressed
permutations).  It is not a gate-level circuit; it applies the logical
operations directly, so it is the cleanest way to confirm the *logic* of the
construction is correct (it gives fidelity 1 at small n).  Gate-level CNOT counts
come from the Qiskit builders, not from here.

NOTE on `cx_count` returned by `run`: it is an *early, optimistic* hand estimate
using a textbook multi-controlled-X cost table and a narrow ripple width.  It has
been superseded by the Qiskit-transpiled counts reported by the other modules;
treat it only as a rough indicator.  The trustworthy export from this file is
`angles()` (and `build_A`).
"""

import numpy as np
from itertools import product
from math import ceil, log2


# ----------------------------------------------------------------------------
# counts & angles
# ----------------------------------------------------------------------------
def build_A(n, s=2):
    """
    Suffix counts A[(l,h)] for the uncapped s-colored Motzkin walk.

    Identical to motzkin_core.build_A (duplicated here so this module is
    self-contained):

        A[(l,h)] = A[(l-1,h)] + s*A[(l-1,h+1)] + [h>0] A[(l-1,h-1)],
        A[(0,0)] = 1.

    The factor s sits on the *up* term (free color choice); the down term is
    unweighted (color forced by LIFO matching).  A[(n,0)] = N = total walks.
    """
    A = {(0, 0): 1}
    for l in range(1, n + 1):
        for h in range(0, n + 1):
            val = (A.get((l - 1, h), 0)
                   + s * A.get((l - 1, h + 1), 0)
                   + (A.get((l - 1, h - 1), 0) if h > 0 else 0))
            if val:
                A[(l, h)] = val
    return A


def angles(n, s=2):
    """
    Compute the sequential-preparation R_y angles.

    Returns (A, theta1, theta2) where A = build_A(n, s) and theta1, theta2 are
    dicts keyed by (site i, incoming height h):

        theta1[(i,h)] : R_y angle on A_i (step vs flat), so that
                        P(A_i = 1) = p_up + p_down.
        theta2[(i,h)] : R_y angle on B_i (down vs up) given a step, so that
                        P(B_i = 1) = p_down / (p_up + p_down).

    Only physically reachable (i, h) are populated: h ranges over
    0 .. min(i, n-i), the heights actually attainable at site i in a length-n
    walk.  Boundary cases produce deterministic angles (0 or pi) automatically;
    e.g. near the right end a step may be *forced* to be a down (theta1 = pi).

    The conversion P -> angle uses theta = 2*atan2(sqrt(P1), sqrt(P0)), which is
    the R_y that rotates |0> to sqrt(P0)|0> + sqrt(P1)|1>.
    """
    A = build_A(n, s)
    th1 = {}
    th2 = {}
    for i in range(n):
        l = n - i                                  # remaining suffix length
        for h in range(0, min(i, n - i) + 1):      # reachable incoming heights
            denom = A.get((l, h), 0)
            if denom == 0:
                continue
            pf = A.get((l - 1, h), 0) / denom              # P(flat)
            pu = s * A.get((l - 1, h + 1), 0) / denom      # P(up), all colors
            pd = (A.get((l - 1, h - 1), 0) / denom) if h > 0 else 0.0  # P(down)
            # A_i : step (prob pu+pd) vs flat (prob pf)
            a_flat = np.sqrt(pf)
            a_step = np.sqrt(pu + pd)
            th1[(i, h)] = 2 * np.arctan2(a_step, a_flat)
            # B_i : down (prob pd) vs up (prob pu), conditioned on a step
            if pu + pd > 0:
                th2[(i, h)] = 2 * np.arctan2(np.sqrt(pd), np.sqrt(pu))
            else:
                th2[(i, h)] = 0.0
    return A, th1, th2


# ----------------------------------------------------------------------------
# tiny exact statevector simulator with idealized controlled gates
# ----------------------------------------------------------------------------
class Sim:
    """
    Minimal exact statevector simulator on Q qubits.

    Gates are applied at the *logical* level using index masks (no gate
    decomposition), which makes it fast enough to validate the construction's
    logic at small n and immune to any gate-synthesis subtleties.  Qubit q is
    bit q of the basis-state integer index.
    """

    def __init__(s, Q):
        s.Q = Q
        s.v = np.zeros(2 ** Q, dtype=complex)
        s.v[0] = 1.0                       # start in |0...0>
        s.idx = np.arange(2 ** Q)

    def bit(s, q):
        """Bit value of qubit q across all basis states (vectorized)."""
        return (s.idx >> q) & 1

    def match(s, controls):
        """Boolean mask of basis states satisfying all (qubit, value) controls."""
        m = np.ones(2 ** s.Q, bool)
        for q, val in controls:
            m &= (s.bit(q) == val)
        return m

    def ry(s, theta, t, controls=()):
        """(Controlled) R_y(theta) on target qubit t where controls are met."""
        m = s.match(controls)
        c = np.cos(theta / 2); sn = np.sin(theta / 2)
        t0 = m & (s.bit(t) == 0)             # states with target = 0 and controls met
        i0 = np.where(t0)[0]; i1 = i0 | (1 << t)
        v0 = s.v[i0].copy(); v1 = s.v[i1].copy()
        s.v[i0] = c * v0 - sn * v1
        s.v[i1] = sn * v0 + c * v1

    def had(s, t, controls=()):
        """(Controlled) Hadamard on target qubit t where controls are met."""
        m = s.match(controls); inv = 1 / np.sqrt(2)
        t0 = m & (s.bit(t) == 0)
        i0 = np.where(t0)[0]; i1 = i0 | (1 << t)
        v0 = s.v[i0].copy(); v1 = s.v[i1].copy()
        s.v[i0] = inv * (v0 + v1)
        s.v[i1] = inv * (v0 - v1)

    def mcx(s, t, controls=()):
        """(Multi-)controlled-X: flip target t on basis states meeting controls."""
        m = s.match(controls) & (s.bit(t) == 0)
        i0 = np.where(m)[0]; i1 = i0 | (1 << t)
        s.v[i0], s.v[i1] = s.v[i1].copy(), s.v[i0].copy()


# ----------------------------------------------------------------------------
# build & (idealized) run the sequential circuit for given n
# ----------------------------------------------------------------------------
def run(n, s=2, simulate=True):
    """
    Build and idealized-simulate the sequential preparation for n sites.

    Qubit layout (3 system qubits per site + ancillas):
        A_i = 3*i, B_i = 3*i+1, C_i = 3*i+2     (system, i = 0..n-1)
            A_i : "is this a step?" (0 = flat)
            B_i : "is it a down?"   (valid only when A_i = 1)
            C_i : color qubit       (used only on up/down steps)
        height register : hbits qubits holding the running height in binary
        color stack     : smax = floor(n/2) qubits storing colors of unmatched ups

    The encoding of one site's three qubits |A B C> :
        flat            = |0 0 0>
        up,   color c   = |1 0 c>
        down, color c   = |1 1 c>

    Per-site procedure (incoming height h):
        1. R_y(theta1) on A_i, multiplexed by the height register  -> step vs flat
        2. R_y(theta2) on B_i, multiplexed by (height, A_i)        -> down vs up
        3. controlled-Hadamard on C_i when (A_i=1, B_i=0)          -> free up color
        4. down step: copy stack top s_{h-1} -> C_i                -> LIFO match
        5. push (up): C_i -> s_h ;  pop-clear (down): s_{h-1} -> 0
        6. height +/- 1 via a controlled ripple add/subtract

    All ancillas (height + stack) return to |0> at the end because every valid
    walk finishes at height 0 with an empty stack, so the prepared system state
    is unentangled from the ancillas (the disentanglement is what makes the
    output the clean target state).

    Returns (sim, cx_count, Q, (3n, hbits, smax)).  `sim` is the Sim object (or
    None if simulate=False).  See the module docstring: `cx_count` here is a
    rough early estimate, NOT the gate-level Qiskit count.
    """
    A, th1, th2 = angles(n, s)
    smax = n // 2
    hbits = max(1, ceil(log2(smax + 1))) if smax > 0 else 1
    Q = 3 * n + hbits + smax
    Aq = lambda i: 3 * i               # "is a step" qubit of site i
    Bq = lambda i: 3 * i + 1           # "is a down" qubit of site i
    Cq = lambda i: 3 * i + 2           # color qubit of site i
    Hbit = lambda k: 3 * n + k         # bit k of the binary height register
    Sq = lambda k: 3 * n + hbits + k   # color-stack cell k
    sim = Sim(Q) if simulate else None

    cx_count = 0

    # --- rough multi-controlled-X cost table (early estimate only) ------------
    def cost_ccx(c):
        return {0: 0, 1: 1, 2: 6, 3: 14, 4: 24, 5: 36, 6: 48}.get(c, 12 * (c - 1))

    def hcontrols(h):
        """Control list fixing the binary height register equal to h."""
        return [(Hbit(k), (h >> k) & 1) for k in range(hbits)]

    def hbits_needed(maxh):
        return 0 if maxh <= 0 else ceil(log2(maxh + 1))

    # height register and stack both start in |0...0>
    for i in range(n):
        maxh_in = min(i, n - i)          # reachable incoming heights are 0..maxh_in
        b = hbits_needed(maxh_in)        # number of height bits "active" here

        # (1) step-type rotation on A_i, multiplexed over the b active height bits.
        #     A height-multiplexed single-qubit gate costs 2^b CNOTs (uniformly
        #     controlled gate identity, Moettoenen et al.).
        for h in range(0, maxh_in + 1):
            if simulate:
                sim.ry(th1[(i, h)], Aq(i), hcontrols(h))
        cx_count += (2 ** b)

        # (2) down-vs-up rotation on B_i, multiplexed over (height, A_i): 2^(b+1).
        if maxh_in >= 1:
            for h in range(1, maxh_in + 1):
                if simulate:
                    sim.ry(th2[(i, h)], Bq(i), hcontrols(h) + [(Aq(i), 1)])
            cx_count += (2 ** (b + 1))

        # (2a) up color: free 2-way choice -> controlled-Hadamard on C_i for an up.
        if simulate:
            sim.had(Cq(i), [(Aq(i), 1), (Bq(i), 0)])
        cx_count += 4   # Hadamard multiplexed over 2 selector qubits

        # (2b) down color: copy stack top s_{h-1} into C_i (LIFO match), addressed
        #      by the height so the correct stack cell is read.
        if maxh_in >= 1:
            for h in range(1, maxh_in + 1):
                if simulate:
                    sim.mcx(Cq(i), hcontrols(h) + [(Aq(i), 1), (Bq(i), 1), (Sq(h - 1), 1)])
            cx_count += 2 ** (b + 2)

        # (3a) push: on an up step copy C_i into the new stack cell s_h.
        for h in range(0, maxh_in + 1):
            if h < smax and simulate:
                sim.mcx(Sq(h), hcontrols(h) + [(Aq(i), 1), (Bq(i), 0), (Cq(i), 1)])
        cx_count += 2 ** (b + 2)

        # (3b) pop-clear: on a down step clear s_{h-1} (now equal to C_i) via CX.
        if maxh_in >= 1:
            for h in range(1, maxh_in + 1):
                if simulate:
                    sim.mcx(Sq(h - 1), hcontrols(h) + [(Aq(i), 1), (Bq(i), 1), (Cq(i), 1)])
            cx_count += 2 ** (b + 2)

        # (4) height update: +1 on an up (A=1,B=0), -1 on a down (A=1,B=1).
        maxh_out = min(i + 1, n - (i + 1))
        bo = hbits_needed(maxh_out)

        def ripple_cost(bb, k):
            """Cost of a k-base-control ripple add/sub across bb bits."""
            if bb == 0:
                return 0
            c = cost_ccx(k)
            for t in range(1, bb):
                c += cost_ccx(k + t)
            return c

        # increment (up). The idealized sim applies the exact +1 permutation on
        # the height register for the states matching (A=1, B=0).
        if simulate:
            mUp = sim.match([(Aq(i), 1), (Bq(i), 0)])
            hval = np.zeros(2 ** Q, int)
            for k in range(hbits):
                hval |= (((sim.idx >> Hbit(k)) & 1) << k)
            newh = np.where(mUp, (hval + 1), hval)
            base = sim.idx & ~(((1 << hbits) - 1) << (3 * n))   # clear height field
            perm = base | (newh << (3 * n))                     # write new height
            sim.v = _apply_perm(sim.v, perm)
        cx_count += ripple_cost(bo, 2)

        # decrement (down).
        if maxh_in >= 1:
            if simulate:
                mDn = sim.match([(Aq(i), 1), (Bq(i), 1)])
                hval = np.zeros(2 ** Q, int)
                for k in range(hbits):
                    hval |= (((sim.idx >> Hbit(k)) & 1) << k)
                newh = np.where(mDn, (hval - 1), hval)
                base = sim.idx & ~(((1 << hbits) - 1) << (3 * n))
                perm = base | (newh << (3 * n))
                sim.v = _apply_perm(sim.v, perm)
            cx_count += ripple_cost(bo, 2)

    return sim, cx_count, Q, (3 * n, hbits, smax)


def _apply_perm(v, perm):
    """Apply the basis-index permutation `perm` to statevector v (out[perm]=v)."""
    out = np.zeros_like(v)
    out[perm] = v
    return out


if __name__ == "__main__":
    # Show a few angles and the (rough) cost estimate; real counts come from the
    # Qiskit builders.
    A, th1, th2 = angles(8)
    print("A(8,0) =", A[(8, 0)], "(= number of colored walks, uniform amp 1/sqrt of this)")
    print("sample angles:  theta1[0,0] =", round(th1[(0, 0)], 5),
          "  theta1[4,0] =", round(th1[(4, 0)], 5))
