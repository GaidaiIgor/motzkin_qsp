"""
Quantum-circuit preparation of the spin-2 (2-colored) Motzkin state on 3N qubits.
================================================================================

Target state
------------
The ground state of the s=2 colored Motzkin chain (Movassagh-Shor) on N spin-2
sites is the uniform superposition of all 2-colored Motzkin words of length N:
strings over {0, u1, u2, d1, d2} that, reading u_k as a colored open bracket and
d_k as a colored close bracket, are balanced and color-matched (with flat moves
'0' allowed anywhere).  Spin-2 dictionary:

    S_z :  +2    +1     0    -1    -2
           u_2   u_1   flat  d_1   d_2

Number of words:  M_4 = 21,  M_6 = 191,  M_8 = 1961.

Qubit encoding (3 qubits per site, exactly 3N qubits total, NO ancillas)
------------------------------------------------------------------------
Site s (s = 1..N) uses qubits (u_s, d_s, c_s) = (3s-3, 3s-2, 3s-1):

    flat -> |000>,   u_k -> |1,0,k-1>,   d_k -> |0,1,k-1>.

Algorithm
---------
Sequential generation, site by site, with suffix-counting amplitudes.
Let D(n,h) = number of colored completions of length n starting at height h
(2 color choices per up step, down colors forced):

    D(0,h) = [h=0],   D(n,h) = D(n-1,h) + 2 D(n-1,h+1) + [h>0] D(n-1,h-1).

At site i (n = N-i+1 remaining sites) and current bracket height h we branch

    flat : D(n-1,h)/D(n,h),   up : 2 D(n-1,h+1)/D(n,h),  down : D(n-1,h-1)/D(n,h),

which telescopes to the exactly uniform amplitude 1/sqrt(D(N,0)) for every
valid word and 0 otherwise.

To know h and the color of the open bracket that a down step must close, the
walk's open-bracket stack is kept in a compact binary "stack register" x:

    empty stack:      x = 1                      (sentinel bit)
    push color c:     x -> 2x + c                (controlled left shift + set bit0)
    pop:              c = x mod 2, x -> x >> 1   (read bit0, clear, right shift)
    height h       <=> position of the leading 1 of x.

A stack of height <= L (plus its colors) fits in L+1 bits — exponentially more
compact than storing (occupancy, color) per level.  Crucially, bit k of x is
placed on physical qubit 3N-1-k, i.e. inside the *not-yet-written tail* of the
3N-qubit register.  Bit k is only ever non-zero while the height can exceed
k-1, and one checks that this window always ends before site N - floor(k/3)
(which owns that physical qubit) is processed.  So the stack register lives
entirely in idle data qubits and vacates them just in time: total qubit count
is exactly 3N with zero ancillas.

The height-dependent branch rotations are implemented as uniformly-controlled
(multiplexed) Ry gates over the stack register: the angle for select value x
is a function of bit_length(x)-1 = height only, so the multiplexor is highly
degenerate and the recursive Shende/Mottonen decomposition prunes well.

Per site i (1 <= i < N):
  1. multiplexed Ry on u_i over x            (up amplitude),
  2. multiplexed Ry on d_i over (x, u_i)     (down vs flat on the u_i=0 branch),
  3. CH(u_i -> c_i)                          (fresh uniform color if up),
  4. push, controlled on u_i:  Fredkin-chain left shift of x, then CCX sets
     bit0 = c_i,
  5. pop, controlled on d_i:   CCX copies bit0 into c_i, CCX clears bit0,
     Fredkin-chain right shift.
Shift chains only span bits that can be occupied, min(i-1, N-i+-1) of them.

Last site: before site N the height is 0 or 1, so x occupies bits (b1,b0)
which sit physically on (d_N, c_N).  Height 1 with color c means x = (1,c),
already equal to the encoding of d_c; height 0 means x = (0,1), which must
become flat (0,0).  Hence site N costs a single anti-controlled CNOT:
flip c_N iff d_N = 0.

Resources (transpiled to {CX, RZ, SX, X}, optimization_level=3, all-to-all):

    N = 4 : 12 qubits, ~137 CX     (verified: fidelity 1.0 by statevector)
    N = 6 : 18 qubits, ~333 CX     (verified: fidelity 1.0 by statevector)
    N = 8 : 24 qubits, ~653 CX     (< 1000 CNOT budget)

Requires: qiskit (tested with 2.4), numpy.
"""

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector


# --------------------------------------------------------------- counting
def make_D(N):
    """D[n][h] = # of 2-colored Motzkin completions of length n from height h."""
    D = [[0] * (N + 2) for _ in range(N + 1)]
    D[0][0] = 1
    for n in range(1, N + 1):
        for h in range(N + 1):
            D[n][h] = D[n-1][h] + 2 * D[n-1][h+1] + (D[n-1][h-1] if h > 0 else 0)
    return D


# ------------------------------------------- multiplexed Ry (uniformly ctrl.)
def apply_ucry(qc, angles, controls, target, eps=1e-12):
    """Apply Ry(angles[j]) to `target` when the control register is |j>
    (controls[0] = least-significant bit).  Recursive multiplexor decomposition
    with pruning of branches on which the angle list is degenerate, so the
    CX cost adapts to the structure of the angles (at most 2^(k+1)-2)."""
    a = np.asarray(angles, dtype=float)
    if a.size == 0 or np.max(np.abs(a)) < eps:
        return
    if len(controls) == 0:
        qc.ry(float(a[0]), target)
        return
    half = a.size // 2
    s = (a[:half] + a[half:]) / 2.0       # part independent of the MSB control
    dlt = (a[:half] - a[half:]) / 2.0     # part that flips sign with the MSB
    if np.max(np.abs(dlt)) < eps:
        apply_ucry(qc, s, controls[:-1], target, eps)
        return
    apply_ucry(qc, s, controls[:-1], target, eps)
    qc.cx(controls[-1], target)
    apply_ucry(qc, dlt, controls[:-1], target, eps)
    qc.cx(controls[-1], target)


# ----------------------------------------------------------------- circuit
def colored_motzkin_circuit(N):
    """State-preparation circuit for the s=2 colored Motzkin state, N sites,
    on exactly 3N qubits (no ancillas)."""
    assert N >= 2 and N % 2 == 0
    D = make_D(N)
    nq = 3 * N
    qc = QuantumCircuit(nq, name=f"motzkin_s2_N{N}")
    u = lambda s: 3 * (s - 1)            # 'up' flag of site s
    d = lambda s: 3 * (s - 1) + 1        # 'down' flag
    c = lambda s: 3 * (s - 1) + 2        # color bit
    xb = lambda k: nq - 1 - k            # stack-register bit k (k = 0 is LSB)

    qc.x(xb(0))                          # x = 1 : empty stack (sentinel)

    for i in range(1, N):                # site N handled separately below
        n = N - i + 1                    # remaining sites, including site i
        m_pre = min(i - 1, n)            # max possible height before site i
        sel = [xb(k) for k in range(m_pre + 1)]

        # (1) up-amplitude rotation on u_i, multiplexed over stack register x
        ang_u = []
        for xv in range(2 ** (m_pre + 1)):
            h = xv.bit_length() - 1                       # height encoded by x
            if xv == 0 or D[n][h] == 0:
                ang_u.append(0.0)                         # unreachable pattern
            else:
                p = 2 * D[n-1][h+1] / D[n][h]             # P(up | h)
                ang_u.append(2 * np.arcsin(np.sqrt(min(1.0, p))))
        apply_ucry(qc, ang_u, sel, u(i))

        # (2) down-vs-flat rotation on d_i (acts on the u_i = 0 branch only),
        #     multiplexed over (x, u_i); angle 0 whenever u_i = 1 or h = 0
        ang_d = []
        for j in range(2 ** (m_pre + 2)):
            uval = j >> (m_pre + 1)
            xv = j & (2 ** (m_pre + 1) - 1)
            h = xv.bit_length() - 1
            if uval == 1 or xv == 0 or h < 1 or (D[n-1][h] + D[n-1][h-1]) == 0:
                ang_d.append(0.0)
            else:
                p = D[n-1][h-1] / (D[n-1][h] + D[n-1][h-1])   # P(down | not up)
                ang_d.append(2 * np.arcsin(np.sqrt(min(1.0, p))))
        apply_ucry(qc, ang_d, sel + [u(i)], d(i))

        # (3) fresh uniform color for an up step
        qc.ch(u(i), c(i))

        # (4) push, controlled on u_i:  x <- 2x + c_i
        m_push = min(i - 1, N - i - 1)   # highest h from which 'up' is allowed
        for k in range(m_push, -1, -1):  # controlled left shift (Fredkin chain)
            qc.cswap(u(i), xb(k), xb(k + 1))
        qc.ccx(u(i), c(i), xb(0))        # bit0 <- color

        # (5) pop, controlled on d_i:  c_i <- x mod 2 ;  x <- x >> 1
        if i >= 2:                       # no down step possible at site 1
            m_pop = min(i - 1, n)
            qc.ccx(d(i), xb(0), c(i))    # read the forced color
            qc.ccx(d(i), c(i), xb(0))    # clear bit0
            for k in range(m_pop):       # controlled right shift
                qc.cswap(d(i), xb(k), xb(k + 1))

    # ---- site N: height in {0,1}; x bits (b1,b0) sit physically on (d_N,c_N).
    #      h=1,color c: x=(1,c) = encoding of d_c already; h=0: (0,1) -> flat.
    qc.x(d(N)); qc.cx(d(N), c(N)); qc.x(d(N))      # flip c_N iff d_N == 0
    return qc


# -------------------------------------------------------------- verification
def target_indices(N):
    """Little-endian basis indices of all 2-colored Motzkin words of length N
    in the chosen encoding (qubit q contributes 2^q)."""
    idxs = []
    def rec(pos, stack, idx):
        if pos == N:
            if not stack:
                idxs.append(idx)
            return
        if len(stack) > N - pos:        # cannot be closed any more
            return
        b = 3 * pos
        rec(pos + 1, stack, idx)                                    # flat
        for col in (0, 1):                                          # up_col
            stack.append(col)
            rec(pos + 1, stack, idx | (1 << b) | (col << (b + 2)))
            stack.pop()
        if stack:                                                   # down
            col = stack.pop()
            rec(pos + 1, stack, idx | (1 << (b + 1)) | (col << (b + 2)))
            stack.append(col)
    rec(0, [], 0)
    return idxs


def run_case(N, verify):
    qc = colored_motzkin_circuit(N)
    tqc = transpile(qc, basis_gates=['cx', 'rz', 'sx', 'x'], optimization_level=3)
    ncx = tqc.count_ops().get('cx', 0)
    M = make_D(N)[N][0]
    print(f"N={N}:  qubits = {qc.num_qubits},  "
          f"M_{N} = {M} Motzkin words,  CX after transpile = {ncx},  "
          f"depth = {tqc.depth()}")
    #assert ncx <= 1000, "CNOT budget exceeded!"
    if verify:
        idxs = np.array(target_indices(N), dtype=np.int64)
        assert len(idxs) == M
        target_state = np.zeros(2**(3*N), dtype=np.float64)
        target_state[idxs] = 1.0 / np.sqrt(M)
        #psi = Statevector(tqc).data
        psi = Statevector(qc).data
        #fid = abs(psi[idxs].sum()) ** 2 / M          # overlap with uniform target
        fid = abs(np.conj(psi) @ target_state)**2
        leak = 1.0 - float(np.sum(np.abs(psi[idxs]) ** 2))
        print(f"        statevector check: fidelity = {fid:.12f}, "
              f"leakage outside Motzkin subspace = {leak:.2e}")
    return tqc


if __name__ == "__main__":
    run_case(4, verify=True)     # 12 qubits — verified exactly
    run_case(6, verify=True)     # 18 qubits — verified exactly
    run_case(8, verify=True)    # 24 qubits — verified exactly, takes a few minutes but succeeds. faster to evaluate without transpilation
    run_case(10, verify=False)
    run_case(12, verify=False)
    run_case(14, verify=False)
    run_case(16, verify=False)
    run_case(18, verify=False)
