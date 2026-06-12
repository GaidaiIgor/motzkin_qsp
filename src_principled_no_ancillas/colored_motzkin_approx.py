"""
Gate-economical (approximate) preparation of the spin-2 colored Motzkin state.
==============================================================================

This is a drop-in companion to `colored_motzkin_prep.py`.  It keeps the exact
3N-qubit / no-ancilla suffix-counting algorithm but adds one tunable knob that
trades a small, *exactly known* fidelity loss for a large reduction in CNOTs:

      L  =  maximum bracket height kept in the superposition.

Why it works
------------
The 2-colored Motzkin walk has an upward bias (each up-step carries 2 colors,
down-steps 1), so heights fluctuate, but the weight is still concentrated at
height ~ O(sqrt(N)) << N/2.  Capping the height at L and *recomputing* the
suffix-counts with that cap (function `make_D_capped`) makes the circuit
telescope to the EXACT uniform superposition over only the words of maximum
height <= L.  Two consequences:

  * Fidelity is analytic and exact:   F(L) = M_L / M ,
    with M_L = D_capped(N,0; L) and M = D(N,0)  (no simulation needed).
  * The stack register shrinks from ~N/2 bits to L+1 bits, so every
    height-multiplexed Ry and every push/pop shift-chain shrinks with it.
    CNOT cost grows steeply with L while fidelity saturates fast, giving a
    very favorable Pareto front (e.g. N=16: -55% CNOT at F=0.991, -69% at
    F=0.93;  N=12: -32% CNOT at F=0.989).

A second knob, `eps` (multiplexor angle pruning), is provided for completeness
but is a *weak* lever (small CNOT savings, fidelity collapses quickly) and is
left at the exact value by default.  Height capping should be preferred.

Set L=None to recover the exact circuit of the original file.

Requires: qiskit (tested 2.4), numpy.
"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector


# --------------------------------------------------------------- counting
def make_D(N):
    """Exact (uncapped) completion counts."""
    D = [[0] * (N + 2) for _ in range(N + 1)]
    D[0][0] = 1
    for n in range(1, N + 1):
        for h in range(N + 1):
            D[n][h] = D[n-1][h] + 2*D[n-1][h+1] + (D[n-1][h-1] if h > 0 else 0)
    return D


def make_D_capped(N, L):
    """D[n][h] = # of 2-colored Motzkin completions of length n from height h
    that never exceed height L (and stay >= 0)."""
    D = [[0] * (L + 2) for _ in range(N + 1)]
    D[0][0] = 1
    for n in range(1, N + 1):
        for h in range(L + 1):
            v = D[n-1][h]
            if h + 1 <= L: v += 2 * D[n-1][h+1]
            if h >= 1:     v += D[n-1][h-1]
            D[n][h] = v
    return D


def fidelity_of_cap(N, L):
    """Exact fidelity |<psi_cap|psi_full>|^2 = M_L / M of the height-L circuit."""
    if L is None or L >= N // 2:
        return 1.0
    return make_D_capped(N, L)[N][0] / make_D(N)[N][0]


# ------------------------------------------- multiplexed Ry (uniformly ctrl.)
def apply_ucry(qc, angles, controls, target, eps=1e-12):
    """Recursive multiplexed-Ry with pruning of branches whose angle spread is
    below `eps`.  eps=1e-12 -> exact.  Larger eps -> approximate (fewer CX)."""
    a = np.asarray(angles, dtype=float)
    if a.size == 0 or np.max(np.abs(a)) < eps:
        return
    if len(controls) == 0:
        qc.ry(float(a[0]), target); return
    half = a.size // 2
    s = (a[:half] + a[half:]) / 2.0
    dlt = (a[:half] - a[half:]) / 2.0
    if np.max(np.abs(dlt)) < eps:
        apply_ucry(qc, s, controls[:-1], target, eps); return
    apply_ucry(qc, s, controls[:-1], target, eps)
    qc.cx(controls[-1], target)
    apply_ucry(qc, dlt, controls[:-1], target, eps)
    qc.cx(controls[-1], target)


# ----------------------------------------------------------------- circuit
def colored_motzkin_circuit(N, L=None, eps=1e-12):
    """State-prep circuit for the s=2 colored Motzkin state on 3N qubits.

    L=None  -> exact uniform over all M Motzkin words (original behavior).
    L=int   -> uniform over words of max height <= L; fidelity = M_L/M exactly.
    eps     -> optional multiplexor pruning threshold (keep at default).
    """
    assert N >= 2 and N % 2 == 0
    cap = (N // 2) if L is None else L
    assert cap >= 1
    D = make_D_capped(N, cap)
    nq = 3 * N
    qc = QuantumCircuit(nq, name=f"motzkin_s2_N{N}_L{cap}")
    u = lambda s: 3 * (s - 1)
    d = lambda s: 3 * (s - 1) + 1
    c = lambda s: 3 * (s - 1) + 2
    xb = lambda k: nq - 1 - k

    qc.x(xb(0))                          # empty-stack sentinel

    for i in range(1, N):
        n = N - i + 1
        m_pre = min(i - 1, n, cap)
        sel = [xb(k) for k in range(m_pre + 1)]

        # (1) up-amplitude rotation, multiplexed over the (capped) stack
        ang_u = []
        for xv in range(2 ** (m_pre + 1)):
            h = xv.bit_length() - 1
            if xv == 0 or h > cap or D[n][h] == 0:
                ang_u.append(0.0)
            else:
                up = 2 * D[n-1][h+1] if h + 1 <= cap else 0      # 0 at h=cap
                ang_u.append(2 * np.arcsin(np.sqrt(min(1.0, up / D[n][h]))))
        apply_ucry(qc, ang_u, sel, u(i), eps)

        # (2) down-vs-flat rotation on the u_i = 0 branch
        ang_d = []
        for j in range(2 ** (m_pre + 2)):
            uval = j >> (m_pre + 1)
            xv = j & (2 ** (m_pre + 1) - 1)
            h = xv.bit_length() - 1
            if uval == 1 or xv == 0 or h < 1 or h > cap or (D[n-1][h] + D[n-1][h-1]) == 0:
                ang_d.append(0.0)
            else:
                ang_d.append(2 * np.arcsin(np.sqrt(min(1.0, D[n-1][h-1] / (D[n-1][h] + D[n-1][h-1])))))
        apply_ucry(qc, ang_d, sel + [u(i)], d(i), eps)

        # (3) fresh uniform color for an up step
        qc.ch(u(i), c(i))

        # (4) push, controlled on u_i:  x <- 2x + c_i   (capped shift chain)
        m_push = min(i - 1, N - i - 1, cap - 1)
        for k in range(m_push, -1, -1):
            qc.cswap(u(i), xb(k), xb(k + 1))
        qc.ccx(u(i), c(i), xb(0))

        # (5) pop, controlled on d_i
        if i >= 2:
            m_pop = min(i - 1, n, cap)
            qc.ccx(d(i), xb(0), c(i))
            qc.ccx(d(i), c(i), xb(0))
            for k in range(m_pop):
                qc.cswap(d(i), xb(k), xb(k + 1))

    # ---- site N: height in {0,1}; flip c_N iff d_N == 0
    qc.x(d(N)); qc.cx(d(N), c(N)); qc.x(d(N))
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
        if len(stack) > N - pos:
            return
        b = 3 * pos
        rec(pos + 1, stack, idx)                                    # flat
        for col in (0, 1):                                          # up_col
            stack.append(col)
            rec(pos + 1, stack, idx | (1 << b) | (col << (b + 2)))
            stack.pop()
        if stack:                                                    # down
            col = stack.pop()
            rec(pos + 1, stack, idx | (1 << (b + 1)) | (col << (b + 2)))
            stack.append(col)
    rec(0, [], 0)
    return idxs


# -------------------------------------------------------------- reporting
def run_case(N, L=None, basis=('cx', 'rz', 'sx', 'x')):
    qc = colored_motzkin_circuit(N, L)
    tqc = transpile(qc, basis_gates=list(basis), optimization_level=3)
    ncx = tqc.count_ops().get('cx', 0)
    F_analytic = fidelity_of_cap(N, L)
    label = "exact" if (L is None or L >= N // 2) else f"L={L}"
    print(f"N={N:2d} {label:>6s}: qubits={qc.num_qubits:3d}  "
          f"CX={ncx:5d}  depth={tqc.depth():5d}  fidelity={F_analytic:.6f}")
    if N <= 8:
        M = make_D(N)[N][0]
        idxs = np.array(target_indices(N), dtype=np.int64)
        assert len(idxs) == M
        target_state = np.zeros(2 ** (3 * N), dtype=np.float64)
        target_state[idxs] = 1.0 / np.sqrt(M)
        psi = Statevector(qc).data
        fid = abs(np.conj(psi) @ target_state) ** 2
        leak = 1.0 - float(np.sum(np.abs(psi[idxs]) ** 2))
        print(f"        statevector check: fidelity = {fid:.12f}, "
              f"leakage outside Motzkin subspace = {leak:.2e}")
    else:
        print(f"        statevector check: --")
    return ncx, F_analytic


if __name__ == "__main__":
    for N in (4, 6, 8, 10, 12, 14, 16):
        print(f"--- N={N} ---")
        run_case(N, L=None)                       # exact baseline
        for L in range(N // 2 - 1, 1, -1):
            run_case(N, L=L)
        print()



