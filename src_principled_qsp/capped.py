"""
capped.py
=========

Approximate preparation of the s=2 colored Motzkin state by HEIGHT CAPPING:
forbid the walk from ever exceeding a chosen maximum height H.

Why this is a principled approximation
--------------------------------------
Across any bipartition, the Schmidt vectors of the colored Motzkin state are
labeled by the bond data (running height h, and the colors of the h currently
open up steps).  The Schmidt weights are organized by height and are degenerate
within a height, and they decrease with h: deep-height configurations are the
least probable.  Discarding all walks that ever reach height > H is therefore
exactly a bond-dimension TRUNCATION that keeps the dominant Schmidt sectors
(heights 0..H) and drops the rare deep ones.

Because the exact ground state has *uniform* amplitudes, the fidelity of the
capped state with the true state has a clean closed form:

        F = |<psi_true | psi_capped>|^2 = |S_H| / |S|,

i.e. simply the fraction of colored walks that never exceed height H.  (Proof:
psi_capped is the normalized uniform superposition over the retained set S_H, a
subset of the support S; the overlap is sqrt(|S_H|/|S|).)  This is verified
numerically against full statevector simulation in fid_vs_full at small n.

Cost benefit
------------
Capping shrinks the binary height register to ceil(log2(H+1)) qubits and the
color stack to H cells, and it removes the widest (largest-control) gates that
dominate the CNOT count near the center of the chain.  Sweeping H traces out a
CNOT-vs-fidelity tradeoff curve.

This module reuses the same per-site "stack machine" as motzkin_n8_circuit.py;
the only change is that the suffix counts, angles, and reachable heights are all
computed under the constraint h <= H.

Functions
---------
  capped_counts(n,H,s) : suffix counts restricted to heights <= H.
  capped_angles(n,H,s) : the R_y angle tables for the capped walk.
  build_capped(n,H,s)  : the Qiskit circuit (capped sequential preparation).
  fid_vs_full(...)     : fidelity of the built circuit against the TRUE (uncapped)
                         uniform state -- equals |S_H|/|S| up to numerics.
  cx(n,H)              : transpiled CNOT count and qubit count.
"""

import numpy as np
from math import ceil, log2
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import UCRYGate, UCGate
from motzkin_core import enumerate_paths


def hbn(m):
    """Number of bits needed to hold integer heights 0..m (0 if m<=0)."""
    return 0 if m <= 0 else ceil(log2(m + 1))


def capped_counts(n, H, s=2):
    """
    Suffix counts A[(l,h)] for the colored Motzkin walk RESTRICTED to height<=H.

    Same recursion as the uncapped case but the up term is dropped whenever it
    would exceed the cap:

        A[(l,h)] = A[(l-1,h)]                      # flat
                 + s*A[(l-1,h+1)]  if h+1 <= H     # up (only if within the cap)
                 + A[(l-1,h-1)]    if h  >  0      # down

    A[(n,0)] is then |S_H|, the number of retained (height-capped) walks.  The
    full count |S| is obtained by calling with H = n (no effective cap).
    """
    A = {(0, 0): 1}
    for l in range(1, n + 1):
        for h in range(0, H + 1):
            v = A.get((l - 1, h), 0)                       # flat
            if h + 1 <= H:
                v += s * A.get((l - 1, h + 1), 0)          # up (within cap)
            if h > 0:
                v += A.get((l - 1, h - 1), 0)              # down
            if v:
                A[(l, h)] = v
    return A


def capped_angles(n, H, s=2):
    """
    R_y angle tables (theta1, theta2) for the height-capped walk.

    Identical construction to motzkin_circuit.angles, but using capped_counts so
    that the conditional probabilities reflect the restricted walk.  At h = H the
    up probability is automatically 0 (no up term in the capped counts), so the
    circuit never tries to push the height past the cap.  Returns (A, th1, th2).
    """
    A = capped_counts(n, H, s)
    th1 = {}
    th2 = {}
    for i in range(n):
        l = n - i
        for h in range(0, min(i, H) + 1):
            den = A.get((l, h), 0)
            if den == 0:
                continue
            pf = A.get((l - 1, h), 0) / den                          # P(flat)
            pu = (s * A.get((l - 1, h + 1), 0) / den) if h + 1 <= H else 0.0  # P(up)
            pd = (A.get((l - 1, h - 1), 0) / den) if h > 0 else 0.0  # P(down)
            th1[(i, h)] = 2 * np.arctan2(np.sqrt(pu + pd), np.sqrt(pf))   # step vs flat
            th2[(i, h)] = (2 * np.arctan2(np.sqrt(pd), np.sqrt(pu))       # down vs up
                           if pu + pd > 0 else 0.0)
    return A, th1, th2


def build_capped(n, H, s=2, nanc=None):
    """
    Capped sequential-preparation circuit (the stack machine of
    motzkin_n8_circuit.build, but every reachable height is clamped to <= H).

    Registers: A/B/C (3 system qubits per site, same |A B C> encoding as
    motzkin_n8_circuit), a binary height register h of ceil(log2(H+1)) qubits, a
    color stack s of H cells, and nanc clean scratch qubits for multi-controlled
    X gates (auto-sized to hbits+1 if None).

    Returns (qc, (A,B,C,h,s,anc)).
    """
    A, th1, th2 = capped_angles(n, H, s)
    smax = H                                   # stack only needs H cells now
    hbits = max(1, ceil(log2(H + 1)))          # height register width under the cap
    if nanc is None:
        nanc = hbits + 1
    Aq = QuantumRegister(n, 'A'); Bq = QuantumRegister(n, 'B'); Cq = QuantumRegister(n, 'C')
    Hq = QuantumRegister(hbits, 'h'); Sq = QuantumRegister(smax, 's'); An = QuantumRegister(nanc, 'anc')
    qc = QuantumCircuit(Aq, Bq, Cq, Hq, Sq, An)

    def mcx(ctrls, tgt, cs):
        """Multi-controlled-X with activation pattern `cs`; v-chain for >2 ctrls."""
        zeros = [c for c, v in zip(ctrls, cs) if v == 0]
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
        """Little-endian bit pattern of height h on b height qubits."""
        return [(h >> k) & 1 for k in range(b)]

    for i in range(n):
        # Reachable heights are now also clamped by the cap H.
        mi = min(i, n - i, H)
        b = hbn(mi)
        hb = list(Hq[:b])
        mo = min(i + 1, n - (i + 1), H)

        # 1. step vs flat: height-multiplexed R_y on A_i (exact 2^b CNOTs).
        if b == 0:
            qc.ry(th1[(i, 0)], Aq[i])
        else:
            qc.append(UCRYGate([th1.get((i, h), 0.0) for h in range(2 ** b)]), [Aq[i]] + hb)

        # 2. down vs up: R_y on B_i multiplexed by (height, A_i); zero unless A=1.
        angsB = [0.0] * (2 ** (b + 1))
        for h in range(1, mi + 1):
            if (i, h) in th2:
                angsB[h + (1 << b)] = th2[(i, h)]
        qc.append(UCRYGate(angsB), [Bq[i]] + hb + [Aq[i]])

        # 3. up color: controlled-Hadamard on C_i for the (A=1,B=0) pattern.
        I2 = np.eye(2, dtype=complex)
        Hm = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)
        qc.append(UCGate([I2, Hm, I2, I2]), [Cq[i], Aq[i], Bq[i]])

        # 4. down color: copy height-addressed stack top s_{h-1} -> C_i (LIFO).
        for h in range(1, mi + 1):
            mcx([Sq[h - 1], Aq[i], Bq[i]] + hb, Cq[i], [1, 1, 1] + hbv(h, b))

        # 5. push (up) C_i -> s_h ; pop-clear (down) reset s_{h-1}.
        for h in range(mi + 1):
            if h < smax:
                mcx([Cq[i], Aq[i], Bq[i]] + hb, Sq[h], [1, 1, 0] + hbv(h, b))
        for h in range(1, mi + 1):
            mcx([Cq[i], Aq[i], Bq[i]] + hb, Sq[h - 1], [1, 1, 1] + hbv(h, b))

        # 6. height +/- 1 ripple (minimal-but-correct widths under the cap).
        for t in range(hbn(mo) - 1, -1, -1):
            mcx([Aq[i], Bq[i]] + list(Hq[:t]), Hq[t], [1, 0] + [1] * t)   # up
        for t in range(hbn(mi) - 1, -1, -1):
            mcx([Aq[i], Bq[i]] + list(Hq[:t]), Hq[t], [1, 1] + [0] * t)   # down

    return qc, (Aq, Bq, Cq, Hq, Sq, An)


def fid_vs_full(n, H, qc, regs, s=2):
    """
    Fidelity of the built capped circuit against the TRUE (uncapped) uniform
    colored Motzkin state.

    Builds the exact target statevector by enumerating all colored walks and
    placing the uniform amplitude 1/sqrt(|S|) on each corresponding computational
    basis state (ancillas in |0>), then returns |<target|state>|^2.  This should
    equal |S_H|/|S| = capped_counts(n,H)[(n,0)] / capped_counts(n,n)[(n,0)].
    Feasible only for small n (full statevector).
    """
    from qiskit.quantum_info import Statevector
    sv = Statevector.from_instruction(qc).data
    paths = enumerate_paths(n, s)
    amp = 1 / np.sqrt(len(paths))                 # FULL (uncapped) uniform target
    Aq, Bq, Cq, Hq, Sq, An = regs
    qidx = {q: i for i, q in enumerate(qc.qubits)}
    tgt = np.zeros(2 ** qc.num_qubits, dtype=complex)
    for p in paths:
        idx = 0
        for i, st in enumerate(p):
            # map step -> (A,B,C) bit values of the encoding |A B C>
            Av, Bv, Cv = (0, 0, 0) if st == 'F' else \
                         ((1, 0, st[1]) if st[0] == 'U' else (1, 1, st[1]))
            idx |= (Av << qidx[Aq[i]]) | (Bv << qidx[Bq[i]]) | (Cv << qidx[Cq[i]])
        tgt[idx] += amp
    return abs(np.vdot(tgt, sv)) ** 2


def cx(n, H):
    """Transpiled CNOT count and total qubit count for the capped circuit."""
    qc, _ = build_capped(n, H)
    t = transpile(qc, basis_gates=['u', 'cx'], optimization_level=3)
    return t.count_ops().get('cx', 0), qc.num_qubits


if __name__ == "__main__":
    # Tradeoff demo: for each cap H, print the predicted fidelity |S_H|/|S| and
    # the transpiled CNOT count.  (Fidelity is exact; cf. fid_vs_full at small n.)
    for n in [4, 6]:
        full = capped_counts(n, n)[(n, 0)]
        print(f"n={n}: total colored walks |S| = {full}")
        for H in range(1, n // 2 + 1):
            SH = capped_counts(n, H)[(n, 0)]
            c, q = cx(n, H)
            print(f"   cap H={H}: CX={c:4d}  qubits={q}  fidelity={SH/full:.4f}"
                  f"{'  (exact)' if SH == full else ''}")
