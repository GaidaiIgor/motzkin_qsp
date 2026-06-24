"""
motzkin_n8_circuit.py
=====================

Explicit, EXACT Qiskit circuit preparing the s=2 colored Motzkin ground state on
n sites (default n=8 -> 24 system qubits), using only CNOTs and single-qubit
rotations.

This is the "stack machine" / sequential-MPS preparation: it sweeps the chain
left to right, at each site deciding flat/up/down with tuned R_y rotations and
maintaining a binary height counter and a LIFO color stack on ancilla qubits so
that down steps can copy the color of their matching up step.  See
motzkin_circuit.py for the derivation of the rotation angles and
motzkin_core.py for the underlying combinatorics.

Verification status
-------------------
  * n=4 : fidelity = 1.0 by full Qiskit statevector simulation.
  * n=6 : fidelity = 1.0 by the exact numpy reference (motzkin_circuit.run).
  * n=8 : 33 qubits is beyond full statevector, so correctness rests on
          (a) the analytic telescoping proof that all amplitudes are equal,
          (b) the exact path-count check (1961 colored walks), and
          (c) identical per-site gate logic to the n=4/6 cases that simulate
              exactly.

Qubit layout
------------
Three system qubits per site i (registers A, B, C):
    A_i : "is this a step?"   (0 = flat, 1 = up or down)
    B_i : "is it a down?"     (meaningful only when A_i = 1)
    C_i : color qubit         (meaningful only on up/down steps; s=2 -> 1 qubit)
Single-site encoding |A B C>:
    flat          = |0 0 0>
    up,  color c  = |1 0 c>
    down, color c = |1 1 c>

Ancilla registers (returned to |0> at the end, hence disentangled):
    h : binary height register, hbits = ceil(log2(floor(n/2)+1)) qubits
        (n=8 -> holds 0..4 in 3 qubits)
    s : color stack, smax = floor(n/2) qubits, one cell per possible open up step
    anc : clean scratch qubits for v-chain multi-controlled-X decompositions
For n=8: 24 + 3 + 4 + 4 = 35 qubits (the scratch count auto-sizes; an earlier
draft hard-coded 2 scratch qubits, which is insufficient for the 6-control gates
at the center of the chain).

Per-site procedure (incoming height h; b = number of active height bits)
-----------------------------------------------------------------------
  1. R_y(theta1[i,h]) on A_i, multiplexed by the height  -> P(step)=p_up+p_down.
  2. R_y(theta2[i,h]) on B_i, multiplexed by (height,A)  -> P(down|step).
  3. controlled-Hadamard on C_i when (A=1,B=0): the free 2-way up-color choice.
  4. down step: copy the stack top s_{h-1} into C_i (the LIFO color match).
  5. push (up): copy C_i into s_h ;  pop-clear (down): reset s_{h-1} to 0.
  6. height +/- 1: a controlled ripple increment (up) / decrement (down).

Why only CNOTs + 1-qubit rotations suffice, and why rotations are essential
--------------------------------------------------------------------------
The state is a uniform superposition over a set whose size (e.g. 1961 for n=8)
is NOT a power of two, so it is provably non-stabilizer: Clifford gates
(CNOT+Hadamard) alone cannot make it.  The non-Clifford content lives entirely
in the tuned R_y rotations (steps 1-2); steps 3-6 are reversible classical
bookkeeping.  The rotations are implemented as uniformly-controlled (multiplexed)
gates, each costing exactly 2^(#controls) CNOTs with no ancilla.
"""

import numpy as np
from math import ceil, log2
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import UCRYGate, UCGate
from motzkin_circuit import angles            # conditional-amplitude R_y angles
from motzkin_core import enumerate_paths


def hbn(m):
    """Number of bits needed to hold integer heights 0..m (0 if m<=0)."""
    return 0 if m <= 0 else ceil(log2(m + 1))


def build(n=8, s=2, nanc=None):
    """
    Build the exact sequential-preparation circuit for n sites.

    Returns (qc, (A, B, C, h, s, anc)) : the QuantumCircuit and its registers.

    nanc : number of clean scratch qubits for multi-controlled-X v-chains.  If
           None it auto-sizes to hbits+1, which covers the largest gate in the
           circuit (up to 3 + hbits controls at the center of the chain).
    """
    A, th1, th2 = angles(n, s)             # rotation-angle tables (dicts on (i,h))
    smax = n // 2                          # max simultaneous open up steps = stack size
    hbits = max(1, ceil(log2(smax + 1)))   # width of the binary height register
    if nanc is None:
        nanc = hbits + 1                   # enough scratch for the widest v-chain MCX

    Aq = QuantumRegister(n, 'A')           # "is a step"
    Bq = QuantumRegister(n, 'B')           # "is a down"
    Cq = QuantumRegister(n, 'C')           # color
    Hq = QuantumRegister(hbits, 'h')       # binary height counter
    Sq = QuantumRegister(smax, 's')        # LIFO color stack
    An = QuantumRegister(nanc, 'anc')      # clean scratch for MCX decompositions
    qc = QuantumCircuit(Aq, Bq, Cq, Hq, Sq, An)

    def mcx(ctrls, tgt, cstate):
        """
        Multi-controlled-X with per-control activation values `cstate` (a list of
        0/1, one per control).  Controls wanting value 0 are sandwiched between X
        gates so the gate fires on the desired control pattern.  For >2 controls
        we use Qiskit's ancilla-assisted "v-chain" decomposition (cost ~6(k-1)
        CNOTs for k controls), borrowing the clean `anc` qubits.
        """
        zeros = [c for c, v in zip(ctrls, cstate) if v == 0]
        for z in zeros:
            qc.x(z)
        k = len(ctrls)
        if k <= 2:
            qc.mcx(ctrls, tgt)
        else:
            qc.mcx(ctrls, tgt, ancilla_qubits=list(An[:k - 2]), mode='v-chain')
        for z in zeros:
            qc.x(z)

    def hbv(h, b):
        """Little-endian list of the low b bits of height h (control pattern)."""
        return [(h >> k) & 1 for k in range(b)]

    for i in range(n):
        mi = min(i, n - i)          # max reachable incoming height at site i
        b = hbn(mi)                 # active height bits at this site
        hb = list(Hq[:b])           # the height qubits used as controls here
        mo = min(i + 1, n - (i + 1))  # max reachable OUTGOING height after site i

        # --- 1. step vs flat : R_y on A_i, multiplexed by the height register.
        #     A uniformly-controlled R_y over b controls is exactly 2^b CNOTs.
        if b == 0:
            qc.ry(th1[(i, 0)], Aq[i])    # height is pinned to 0 here -> plain R_y
        else:
            qc.append(UCRYGate([th1.get((i, h), 0.0) for h in range(2 ** b)]),
                      [Aq[i]] + hb)

        # --- 2. down vs up : R_y on B_i, multiplexed by (height, A_i).
        #     Angle is 0 unless A_i=1 (so flats are untouched).  The select
        #     register is [height bits] + [A_i]; A_i is the highest select bit,
        #     so the "A=1" half of the table holds the real angles.
        angsB = [0.0] * (2 ** (b + 1))
        for h in range(1, mi + 1):
            if (i, h) in th2:
                angsB[h + (1 << b)] = th2[(i, h)]   # index with A_i (top) = 1
        qc.append(UCRYGate(angsB), [Bq[i]] + hb + [Aq[i]])

        # --- 3. up color : free 2-way choice -> controlled-Hadamard on C_i.
        #     Implemented as a uniformly-controlled 1-qubit gate over (A_i, B_i):
        #     apply H only on the pattern (A=1, B=0) = "up", identity otherwise.
        I2 = np.eye(2, dtype=complex)
        Hm = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)
        # UCGate select index = A + 2*B ; pattern A=1,B=0 -> index 1 -> apply H.
        qc.append(UCGate([I2, Hm, I2, I2]), [Cq[i], Aq[i], Bq[i]])

        # --- 4. down color : copy stack top s_{h-1} into C_i (LIFO match),
        #     height-addressed so the correct stack cell is read for each h.
        for h in range(1, mi + 1):
            mcx([Sq[h - 1], Aq[i], Bq[i]] + hb, Cq[i], [1, 1, 1] + hbv(h, b))

        # --- 5a. push (up step): copy C_i into the freshly-opened cell s_h.
        for h in range(mi + 1):
            if h < smax:
                mcx([Cq[i], Aq[i], Bq[i]] + hb, Sq[h], [1, 1, 0] + hbv(h, b))
        # --- 5b. pop-clear (down step): C_i now equals s_{h-1}, so a CX resets
        #     that cell back to |0>, keeping the stack clean for reuse.
        for h in range(1, mi + 1):
            mcx([Cq[i], Aq[i], Bq[i]] + hb, Sq[h - 1], [1, 1, 1] + hbv(h, b))

        # --- 6. height update by a controlled ripple add/subtract.
        #     Widths are kept minimal-but-correct: the carry/borrow can never
        #     propagate beyond the maximum reachable height, so an up uses
        #     hbn(mo) bits and a down uses hbn(mi) bits.  Each bit-flip is
        #     controlled on (A,B) plus the lower height bits (the carry chain).
        for t in range(hbn(mo) - 1, -1, -1):                       # +1 on up steps
            mcx([Aq[i], Bq[i]] + list(Hq[:t]), Hq[t], [1, 0] + [1] * t)
        for t in range(hbn(mi) - 1, -1, -1):                       # -1 on down steps
            mcx([Aq[i], Bq[i]] + list(Hq[:t]), Hq[t], [1, 1] + [0] * t)

    return qc, (Aq, Bq, Cq, Hq, Sq, An)


if __name__ == "__main__":
    from qiskit import transpile
    # Print the gate-level CNOT count (transpiled to {u, cx}) for a few sizes.
    for n in (4, 6, 8):
        qc, _ = build(n)
        t = transpile(qc, basis_gates=['u', 'cx'], optimization_level=3)
        print(f"n={n}: {qc.num_qubits} qubits, transpiled CX = {t.count_ops().get('cx', 0)}")
