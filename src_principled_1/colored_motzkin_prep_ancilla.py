"""
Quantum-circuit preparation of the spin-2 (2-colored) Motzkin state on 3N qubits
-- ANCILLA (O(log N) height-counter) variant.
================================================================================

This file is a drop-in companion to ``colored_motzkin_prep.py``.  It targets the
SAME state with the SAME 3-qubits-per-site data encoding, but trades the
ancilla-free design for an explicit O(log N)-qubit binary *height counter*.

Why
---
In the ancilla-free version the bracket height is read out of a packed binary
"stack register" x as ``bit_length(x)-1``.  The height-dependent branch
rotations are therefore uniformly-controlled R_y gates multiplexed over the
WHOLE stack register -- up to ~N/2 selector qubits for the middle site.  Even
though the angle depends only on the height (so the multiplexor is highly
degenerate), the recursive decomposition still costs ~2^(N/2) CX in the worst
case.  That exponential is the price of being ancilla-free.

The fix (exactly as suggested by the complexity analysis): keep the *colors* in
the packed shift-register stack x (its push/pop are already linear and cheap),
but hold the *height* separately in a small binary counter of
``ceil(log2(N/2 + 1))`` ancillas.  The height-dependent rotations are then
multiplexed over only ``nc = O(log N)`` counter qubits, i.e. each is a
counter-controlled R_y of poly(N) -- in fact O(N) -- cost, killing the
exponential.

Crucially the *data-qubit evolution is identical branch-by-branch*: on any basis
path the counter equals the height equals ``bit_length(x)-1``, so the angle the
counter-controlled rotation applies is exactly the angle the stack-controlled
rotation would have applied.  Hence fidelity is unchanged (still 1.0); only the
gate count and depth differ.  The counter is incremented on every 'up', decremented
on every 'down', and is cleaned back to |0> at the final site, so it factorizes
out and the 3N data qubits hold the pure Motzkin state.

Qubit budget: 3N data qubits  +  nc = ceil(log2(N/2+1)) ancillas.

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
    with pruning of degenerate branches (CX cost adapts to the angle structure;
    at most 2^(k+1)-2 for k controls)."""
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


# ------------------------------------------- controlled binary +/- 1 counter
def ctrl_increment(qc, ctrl, reg):
    """In-place controlled (+1 mod 2^len) on binary counter `reg`
    (reg[0] = LSB), applied iff `ctrl` = 1.  Ripple of MCX, MSB-first so each
    carry reads the pre-increment lower bits.  O(nc) MCX, O(nc) controls each."""
    nc = len(reg)
    for j in range(nc - 1, -1, -1):
        ctrls = [ctrl] + reg[:j]
        if len(ctrls) == 1:
            qc.cx(ctrls[0], reg[j])
        else:
            qc.mcx(ctrls, reg[j])


def ctrl_decrement(qc, ctrl, reg):
    """In-place controlled (-1 mod 2^len); exact inverse of ctrl_increment."""
    nc = len(reg)
    for j in range(nc):
        ctrls = [ctrl] + reg[:j]
        if len(ctrls) == 1:
            qc.cx(ctrls[0], reg[j])
        else:
            qc.mcx(ctrls, reg[j])


# ----------------------------------------------------------------- circuit
def colored_motzkin_circuit_ancilla(N):
    """State-prep circuit for the s=2 colored Motzkin state, N sites, on
    3N data qubits + nc = ceil(log2(N/2+1)) height-counter ancillas.

    The color stack x lives (as in the ancilla-free scheme) in the idle data
    tail; only the *height* is moved into the explicit counter so that the
    branch rotations multiplex over O(log N) qubits instead of O(N)."""
    assert N >= 1
    D = make_D(N)
    max_h = N // 2
    nc = max(1, max_h.bit_length())          # ceil(log2(max_h+1)) counter bits
    nq_data = 3 * N
    nq = nq_data + nc
    qc = QuantumCircuit(nq, name=f"motzkin_s2_anc_N{N}")

    u = lambda s: 3 * (s - 1)                # 'up' flag of site s
    d = lambda s: 3 * (s - 1) + 1            # 'down' flag
    c = lambda s: 3 * (s - 1) + 2            # color bit
    xb = lambda k: nq_data - 1 - k           # color-stack bit k (k=0 LSB), idle tail
    cnt = [nq_data + k for k in range(nc)]   # height counter, nc ancillas (LSB first)

    qc.x(xb(0))                              # color stack sentinel : empty stack
    # height counter starts in |0...0> = height 0

    for i in range(1, N):                    # site N handled separately below
        n = N - i + 1                        # remaining sites, including site i
        m_pre = min(i - 1, n)                # max possible height before site i
        hmax = min(max_h, m_pre)
        active_height_counter_bits = cnt[:hmax.bit_length()]

        # (1) up-amplitude rotation on u_i, multiplexed over active height bits
        ang_u = [0.0] * (2 ** len(active_height_counter_bits))
        for h in range(hmax + 1):
            if D[n][h] == 0:
                continue
            p = 2 * D[n-1][h+1] / D[n][h]            # P(up | height h)
            ang_u[h] = 2 * np.arcsin(np.sqrt(min(1.0, p)))
        apply_ucry(qc, ang_u, active_height_counter_bits, u(i))

        # (2) down-vs-flat rotation on d_i, multiplexed over active height bits and u_i;
        #     angle 0 whenever u_i = 1 or h = 0
        ang_d = [0.0] * (2 ** (len(active_height_counter_bits) + 1))
        for h in range(1, hmax + 1):
            denom = D[n-1][h] + D[n-1][h-1]
            if denom == 0:
                continue
            p = D[n-1][h-1] / denom                  # P(down | not up)
            ang_d[h] = 2 * np.arcsin(np.sqrt(min(1.0, p)))   # u_i=0 half only
        apply_ucry(qc, ang_d, active_height_counter_bits + [u(i)], d(i))

        # (3) fresh uniform color for an up step
        qc.ch(u(i), c(i))

        # (4) push, controlled on u_i:  color stack x <- 2x + c_i ;  counter += 1
        m_push = min(i - 1, N - i - 1)
        for k in range(m_push, -1, -1):              # controlled left shift
            qc.cswap(u(i), xb(k), xb(k + 1))
        qc.ccx(u(i), c(i), xb(0))                    # bit0 <- color
        outgoing_height_counter_bits = cnt[:min(max_h, i, N - i).bit_length()]
        ctrl_increment(qc, u(i), outgoing_height_counter_bits)                # height h -> h+1

        # (5) pop, controlled on d_i:  c_i <- x mod 2 ;  x <- x >> 1 ; counter -= 1
        if i >= 2:                                   # no down step at site 1
            m_pop = min(i - 1, n)
            qc.ccx(d(i), xb(0), c(i))                # read the forced color
            qc.ccx(d(i), c(i), xb(0))                # clear bit0
            for k in range(m_pop):                   # controlled right shift
                qc.cswap(d(i), xb(k), xb(k + 1))
            ctrl_decrement(qc, d(i), active_height_counter_bits)            # height h -> h-1

    # ---- site N: height in {0,1}; x bits (b1,b0) sit physically on (d_N,c_N).
    #      h=1,color c: x=(1,c) = encoding of d_c already; h=0: (0,1) -> flat.
    qc.x(d(N)); qc.cx(d(N), c(N)); qc.x(d(N))        # flip c_N iff d_N == 0
    # ---- clean the counter.  Entering site N the height is h_{N-1} in {0,1},
    #      so the counter holds only bit0 = h_{N-1}, and after the line above
    #      d_N = 1 iff h_{N-1} = 1.  Hence cnt[0] == d_N on the support, and
    #      one CNOT zeroes the counter, disentangling the ancilla.
    qc.cx(d(N), cnt[0])
    return qc


# -------------------------------------------------------------- verification
def target_indices(N):
    """Little-endian basis indices of all 2-colored Motzkin words of length N
    in the chosen encoding (qubit q contributes 2^q).  Ancilla qubits sit at
    higher indices and are 0, so these indices are also the full-register
    indices of the prepared state."""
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
        if stack:                                                   # down
            col = stack.pop()
            rec(pos + 1, stack, idx | (1 << (b + 1)) | (col << (b + 2)))
            stack.append(col)
    rec(0, [], 0)
    return idxs


def prepare_motzkin_state_info(N: int, verify: bool) -> dict:
    """Prepares, transpiles, and optionally verifies an ancilla Motzkin circuit.
    :param N: Number of spin-2 sites in the Motzkin chain.
    :param verify: Whether to compare the transpiled circuit statevector with the exact target state.
    :return: Dictionary containing circuit size, Motzkin count, transpiled CX count and depth, and verification data if requested."""
    qc = colored_motzkin_circuit_ancilla(N)
    nc = qc.num_qubits - 3 * N
    M = make_D(N)[N][0]
    info = {"N": N, "qubits": qc.num_qubits, "ancillas": nc, "M": M}
    tqc = transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=3)
    info["cx"] = tqc.count_ops().get("cx", 0)
    info["depth"] = tqc.depth()
    if verify:
        idxs = np.array(target_indices(N), dtype=np.int64)
        assert len(idxs) == M
        target_state = np.zeros(2 ** qc.num_qubits, dtype=np.float64)
        target_state[idxs] = 1.0 / np.sqrt(M)
        psi = Statevector(tqc).data
        fid = abs(np.conj(psi) @ target_state) ** 2
        leak = 1.0 - float(np.sum(np.abs(psi[idxs]) ** 2))
        info["fid"] = fid
        info["leak"] = leak
    return info


def run_case(N: int, verify: bool) -> dict:
    """Runs a Motzkin preparation case and prints the historical report format.
    :param N: Number of spin-2 sites in the Motzkin chain.
    :param verify: Whether to compare the transpiled circuit statevector with the exact target state.
    :return: Dictionary containing circuit size, Motzkin count, transpiled CX count and depth, and verification data if requested."""
    info = prepare_motzkin_state_info(N, verify)
    print(f"N={N}:  qubits = {info["qubits"]} (=3N+{info["ancillas"]} anc),  "
          f"M_{N} = {info["M"]} Motzkin words,  CX after transpile = {info["cx"]},  "
          f"depth = {info["depth"]}")
    if verify:
        print(f"        statevector check: fidelity = {info["fid"]:.12f}, "
              f"leakage outside Motzkin (ancilla=0) subspace = {info["leak"]:.2e}")
    return info


if __name__ == "__main__":
    # --- exact statevector verification (cheap, only run for N <= 6) ---------
    print("== exact statevector verification (data qubits + ancilla=0) ==")
    run_case(2, verify=True)
    run_case(4, verify=True)
    run_case(6, verify=True)

    # --- transpiled resource estimates only (NO statevector) for larger N ----
    print("\n== transpiled resource estimates (no statevector) ==")
    for N in (8, 10, 12, 14, 16, 18):
        run_case(N, verify=False)

# ---------------------------------------------------------------------------
# MEASURED RESULTS (qiskit 2.4, basis {cx,rz,sx,x}, optimization_level=3,
# all-to-all coupling).  "orig" = ancilla-free colored_motzkin_prep.py.
#
#    N | orig CX  orig depth | anc CX  anc depth  anc qubits | CX ratio
#   ---+--------------------+----------------------------------+---------
#    2 |    17        42     |   19       36       7 (3N+1)    |  1.12
#    4 |   137       324     |  170      346      14 (3N+2)    |  1.24
#    6 |   333       789     |  342      701      20 (3N+2)    |  1.03
#    8 |   653      1571     |  840     1709      27 (3N+3)    |  1.29
#   10 |  1193      2954     | 1160     2364      33 (3N+3)    |  0.97
#   12 |  2145      5515     | 1508     3079      39 (3N+3)    |  0.70
#   14 |  3893     10406     | 1884     3854      45 (3N+3)    |  0.48
#   16 |   (~7e3)   (~2e4)   | 3324     7176      52 (3N+4)    |  ~0.47
#   18 |   (~1.3e4) (~3.5e4) | 3900     8411      58 (3N+4)    |  ~0.30
#
# Findings:
#  * Correctness: identical fidelity 1.0 (the counter equals the height on
#    every basis branch, so the data-qubit evolution is unchanged; the counter
#    is cleaned to |0> at site N and factorizes out).
#  * Qubits: +nc = +ceil(log2(N/2+1)) ancillas  (1..4 for N<=16) -- the price.
#  * Small N (<=8): the ancilla version is slightly MORE expensive -- the
#    counter (mcx) overhead is not yet amortised and the original's stack
#    multiplexor is still narrow.
#  * Crossover ~N=10.  For N>=12 the ancilla version wins decisively and the
#    gap widens: the original's CX ~doubles every two sites (2^{N/2} multiplexor),
#    while the ancilla version grows ~linearly within each counter-width band
#    (step jumps only when nc gains a bit, at N=8,16,32,...).
#  * DEPTH improves even more than CX (e.g. N=14: 10406 -> 3854, 0.37x), because
#    the wide degenerate multiplexors -- the deepest part of the original -- are
#    replaced by narrow O(log N) ones.
#  * The remaining cost is dominated by the rotations themselves (counter mcx
#    is minor), now O(N) per rotation / O(N^2) total -- i.e. exponential traded
#    for polynomial, exactly the predicted gain.
# ---------------------------------------------------------------------------
