# https://claude.ai/chat/65359997-e5ea-421f-8a18-4901c2824796
"""
O(L) height-conditioned rotations for colored-Motzkin state prep, replacing the
~2^L uniformly-controlled (multiplexed) Ry blocks of colored_motzkin_prep.py.

Construction
------------
The stack register is CONTIGUOUS: the sentinel (topmost 1) sits at bit = height,
the open-bracket colors occupy the bits below it, and every bit ABOVE the
sentinel is 0.  Therefore

    height == h   <=>   xb(h)=1  AND  z_h ,     z_h := AND_{k>h} (xb(k)==0).

z_h is exactly the reversible form of a "seen-a-1-above" flag.  A single qubit
cannot hold this reversibly (in-place OR/AND is not injective), so we compute
the whole prefix chain z_m, z_{m-1}, ..., z_0 top-down with one (anti-)Toffoli
per step into m+1 borrowed idle tail qubits, tap each height once with a 2- or
3-controlled Ry (the angle depends ONLY on h), then uncompute the chain.

Cost per site:  O(L) Toffolis + O(L) controlled-Ry, versus the previous ~2^L.

The borrowed qubits sit in the idle tail just below the stack (xb(m+1..2m+1)).
That region is guaranteed |0> while 2m+1 <= idle-tail length; near the end of
the chain the tail is consumed, so for those few late sites (where m is small
anyway) we fall back to the original exact multiplexor.  Net state is unchanged:
fidelity is still exactly M_L / M.
"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import RYGate, XGate


def make_D_capped(N, L):
    D = [[0]*(L+2) for _ in range(N+1)]; D[0][0] = 1
    for n in range(1, N+1):
        for h in range(L+1):
            v = D[n-1][h]
            if h+1 <= L: v += 2*D[n-1][h+1]
            if h >= 1:   v += D[n-1][h-1]
            D[n][h] = v
    return D


def make_D(N):
    D = [[0]*(N+2) for _ in range(N+1)]; D[0][0] = 1
    for n in range(1, N+1):
        for h in range(N+1):
            D[n][h] = D[n-1][h] + 2*D[n-1][h+1] + (D[n-1][h-1] if h > 0 else 0)
    return D


def fidelity_of_cap(N, L):
    if L is None or L >= N//2: return 1.0
    return make_D_capped(N, L)[N][0] / make_D(N)[N][0]


# ---- exact 2^k multiplexor (fallback for the final sites) -------------------
def apply_ucry(qc, angles, controls, target, eps=1e-12):
    a = np.asarray(angles, float)
    if a.size == 0 or np.max(np.abs(a)) < eps: return
    if len(controls) == 0:
        qc.ry(float(a[0]), target); return
    half = a.size//2; s = (a[:half]+a[half:])/2.0; dlt = (a[:half]-a[half:])/2.0
    if np.max(np.abs(dlt)) < eps:
        apply_ucry(qc, s, controls[:-1], target, eps); return
    apply_ucry(qc, s, controls[:-1], target, eps)
    qc.cx(controls[-1], target)
    apply_ucry(qc, dlt, controls[:-1], target, eps)
    qc.cx(controls[-1], target)


def _cry(qc, theta, ctrls, states, target, eps=1e-12):
    if abs(theta) < eps: return
    val = sum((1 << j) for j, s in enumerate(states) if s == 1)
    qc.append(RYGate(theta).control(len(ctrls), ctrl_state=val), ctrls + [target])


def colored_motzkin_circuit_linmux(N, L=None, eps=1e-12, linear_min_m=6, force_linear=False):
    assert N >= 2 and N % 2 == 0
    cap = (N//2) if L is None else L
    assert cap >= 1
    D = make_D_capped(N, cap)
    nq = 3*N
    qc = QuantumCircuit(nq, name=f"motzkin_linmux_N{N}_L{cap}")
    u = lambda s: 3*(s-1); d = lambda s: 3*(s-1)+1; c = lambda s: 3*(s-1)+2
    xb = lambda k: nq-1-k

    qc.x(xb(0))
    for i in range(1, N):
        n = N - i + 1
        m = min(i-1, n, cap)
        sel = [xb(k) for k in range(m+1)]

        # room for m+1 borrowed ancillas just below the stack? lowest = xb(2m+1)=3N-2-2m
        room = (nq - 2 - 2*m) >= 3*i        # idle-tail qubits don't touch site i
        # linear prefix-chain wins only once 2^m dominates; below that the
        # direct multiplexor is cheaper, so pick per-site whichever is smaller.
        use_linear = room and (force_linear or m >= linear_min_m)

        if use_linear:
            anc = [xb(m+1+j) for j in range(m+1)]            # z_0..z_m (borrowed, |0>)
            qc.x(anc[m])                                     # z_m = 1
            for h in range(m-1, -1, -1):                     # z_h = z_{h+1} & (sel[h+1]==0)
                qc.append(XGate().control(2, ctrl_state=0b01), [anc[h+1], sel[h+1], anc[h]])
            for h in range(m+1):                             # up rotation
                if D[n][h] == 0: continue
                up = 2*D[n-1][h+1] if h+1 <= cap else 0
                _cry(qc, 2*np.arcsin(np.sqrt(min(1.0, up/D[n][h]))), [sel[h], anc[h]], [1, 1], u(i), eps)
            for h in range(1, m+1):                          # down-vs-flat (u_i==0)
                den = D[n-1][h] + D[n-1][h-1]
                if den == 0: continue
                _cry(qc, 2*np.arcsin(np.sqrt(min(1.0, D[n-1][h-1]/den))), [sel[h], anc[h], u(i)], [1, 1, 0], d(i), eps)
            for h in range(0, m):                            # uncompute chain
                qc.append(XGate().control(2, ctrl_state=0b01), [anc[h+1], sel[h+1], anc[h]])
            qc.x(anc[m])
        else:                                                # fallback: exact 2^m multiplexor
            ang_u = []
            for xv in range(2**(m+1)):
                h = xv.bit_length()-1
                if xv == 0 or h > cap or D[n][h] == 0: ang_u.append(0.0)
                else:
                    up = 2*D[n-1][h+1] if h+1 <= cap else 0
                    ang_u.append(2*np.arcsin(np.sqrt(min(1.0, up/D[n][h]))))
            apply_ucry(qc, ang_u, sel, u(i), eps)
            ang_d = []
            for j in range(2**(m+2)):
                uval = j >> (m+1); xv = j & (2**(m+1)-1); h = xv.bit_length()-1
                if uval == 1 or xv == 0 or h < 1 or h > cap or (D[n-1][h]+D[n-1][h-1]) == 0: ang_d.append(0.0)
                else: ang_d.append(2*np.arcsin(np.sqrt(min(1.0, D[n-1][h-1]/(D[n-1][h]+D[n-1][h-1])))))
            apply_ucry(qc, ang_d, sel + [u(i)], d(i), eps)

        qc.ch(u(i), c(i))                                    # color
        m_push = min(i-1, N-i-1, cap-1)                      # push
        for k in range(m_push, -1, -1): qc.cswap(u(i), xb(k), xb(k+1))
        qc.ccx(u(i), c(i), xb(0))
        if i >= 2:                                           # pop
            m_pop = min(i-1, n, cap)
            qc.ccx(d(i), xb(0), c(i)); qc.ccx(d(i), c(i), xb(0))
            for k in range(m_pop): qc.cswap(d(i), xb(k), xb(k+1))

    qc.x(d(N)); qc.cx(d(N), c(N)); qc.x(d(N))
    return qc


def run_case(N, L=None, linear_min_m=6):
    from qiskit import transpile
    qc = colored_motzkin_circuit_linmux(N, L, linear_min_m=linear_min_m)
    tqc = transpile(qc, basis_gates=['cx', 'rz', 'sx', 'x'], optimization_level=3)
    ncx = tqc.count_ops().get('cx', 0)
    F = fidelity_of_cap(N, L)
    lbl = "exact" if (L is None or L >= N // 2) else f"L={L}"
    print(f"N={N:2d} {lbl:>6s}: qubits={qc.num_qubits:3d}  CX={ncx:5d}  "
          f"depth={tqc.depth():6d}  fidelity={F:.6f}")
    return ncx, F


if __name__ == "__main__":
    # Lossless: exact circuit, big CNOT cuts that grow with N
    print("exact circuits (fidelity 1.0):")
    for N in (12, 14, 16, 18, 20):
        run_case(N, L=None)
    print("\ncombine with height truncation (N=16):")
    for L in (4, 5, 6, 7, None):
        run_case(16, L=L)
