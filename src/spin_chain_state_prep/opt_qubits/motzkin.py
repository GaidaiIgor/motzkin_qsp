"""
Prepares the spin-2 (2-colored) Motzkin state on exactly 3 * num_sites data
qubits with no ancillas, with an optional height cap for cheaper approximation.
================================================================================

Builds a site-by-site state-preparation circuit for the standard
3-qubits-per-site encoding.  A dynamic-programming table stores the number of
valid colored Motzkin completions for each remaining length and current height.
Those counts set the local up, down, and flat branch probabilities.

State layout
------------
The walk's open-bracket stack is kept in a compact binary stack register x
located in the idle data tail (bit k of x on qubit 3 * num_sites - 1 - k):

    empty stack:      x = 1                      (sentinel bit)
    push color c:     x -> 2x + c                (controlled left shift + set bit 0)
    pop:              c = x mod 2, x -> x >> 1   (read bit 0, clear, right shift)
    height h       <=>  position of the leading 1 of x.

Bit k of x is only ever non-zero while the height can exceed k - 1, a window
that always closes before the site owning that physical qubit is processed, so
the stack register lives entirely in idle data qubits and vacates them just in
time: the total qubit count is exactly 3 * num_sites with zero ancillas.

Height cap
----------
With ``height_cap = L`` the completion counts are recomputed with heights
capped at L, and the circuit telescopes to the exact uniform superposition
over only the Motzkin words of maximum height <= L.  The fidelity against the
full state is analytic: fidelity_of_cap(num_sites, L) = M_L / M.  The stack
register, every rotation, and every shift chain shrink with the cap, giving a
favorable CX-vs-fidelity trade because the walk weight concentrates at heights
~ O(sqrt(num_sites)).  ``height_cap = None`` prepares the exact state.

Height-conditioned rotations
----------------------------
The branch rotations depend only on the height, i.e. on the position of the
leading 1 of x.  Two interchangeable implementations are used per site:

* a uniformly-controlled Ry multiplexed over the whole stack window, whose
  recursive decomposition prunes degenerate angles but costs up to ~2^window;
* a linear-cost decoder: height == h  <=>  bit h of x is 1 AND every bit above
  is 0.  The "no bits above" prefix flags are computed top-down with one
  anti-controlled Toffoli per level into borrowed idle-tail qubits (guaranteed
  |0> while there is room below the stack), each height is tapped with a
  single 2- or 3-controlled Ry, and the flag chain is uncomputed.

The builder picks the decoder once the stack window reaches
``linear_decoder_min_height`` (where 2^window dominates) and the tail has room
for the borrowed flags; otherwise it uses the multiplexor.  Near the end of
the chain the tail is consumed, but there the window is small anyway.

The final site reads the leftover stack: before site num_sites - 1 the height
is 0 or 1, so x occupies bits (1, 0) which sit physically on the site's own
down flag and color qubits.  Height 1 with color col means x = (1, col),
already the encoding of a col-colored down step; height 0 means x = (0, 1),
which one anti-controlled CNOT turns into the flat encoding (0, 0).

Qubit budget: exactly 3 * num_sites data qubits, no ancillas.

Requires: qiskit (tested with 2.4), numpy.
"""

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import RYGate, XGate
from qiskit.quantum_info import Statevector


def build_completion_counts(num_sites, height_cap=None):
    """counts[sites_left][h] = # of 2-colored Motzkin completions of length sites_left from height h
    that never exceed height_cap.
    :param num_sites: Number of spin-2 sites in the Motzkin chain.
    :param height_cap: Maximum bracket height kept, or None for the exact (uncapped) counts.
    :return: Completion-count table indexed by [sites_left][height]."""
    max_height = num_sites // 2 if height_cap is None else height_cap
    counts = [[0] * (max_height + 2) for _ in range(num_sites + 1)]
    counts[0][0] = 1
    for sites_left in range(1, num_sites + 1):
        for h in range(max_height + 1):
            total = counts[sites_left - 1][h]
            if h + 1 <= max_height:
                total += 2 * counts[sites_left - 1][h + 1]
            if h >= 1:
                total += counts[sites_left - 1][h - 1]
            counts[sites_left][h] = total
    return counts


def fidelity_of_cap(num_sites, height_cap):
    """Exact fidelity |<capped|full>|^2 = M_cap / M of the height-capped state against the full Motzkin state.
    :param num_sites: Number of spin-2 sites in the Motzkin chain.
    :param height_cap: Maximum bracket height kept, or None for the exact state.
    :return: Analytic fidelity of the capped uniform superposition."""
    if height_cap is None or height_cap >= num_sites // 2:
        return 1.0
    return build_completion_counts(num_sites, height_cap)[num_sites][0] / build_completion_counts(num_sites)[num_sites][0]


def up_step_angle(counts, sites_left, h, height_cap):
    """Ry angle encoding P(up | height h) on the up flag; 0 when an up step is impossible.
    :param counts: Completion-count table from build_completion_counts.
    :param sites_left: Remaining sites, including the current one.
    :param h: Current bracket height.
    :param height_cap: Maximum allowed bracket height.
    :return: Rotation angle 2 * arcsin(sqrt(P(up | h)))."""
    if counts[sites_left][h] == 0:
        return 0.0
    p_up = 2 * counts[sites_left - 1][h + 1] / counts[sites_left][h] if h + 1 <= height_cap else 0.0
    return 2 * np.arcsin(np.sqrt(min(1.0, p_up)))


def down_step_angle(counts, sites_left, h):
    """Ry angle encoding P(down | not up, height h) on the down flag; 0 when a down step is impossible.
    :param counts: Completion-count table from build_completion_counts.
    :param sites_left: Remaining sites, including the current one.
    :param h: Current bracket height.
    :return: Rotation angle 2 * arcsin(sqrt(P(down | not up, h)))."""
    if h < 1:
        return 0.0
    total = counts[sites_left - 1][h] + counts[sites_left - 1][h - 1]
    if total == 0:
        return 0.0
    return 2 * np.arcsin(np.sqrt(min(1.0, counts[sites_left - 1][h - 1] / total)))


def apply_uniformly_controlled_ry(qc, angles, controls, target, eps=1e-12):
    """Applies Ry(angles[j]) to target when controls encode j in little-endian order.
    Recursive halving decomposition that prunes branches with degenerate angle tables,
    so the CX cost adapts to the angle structure (at most 2^(k+1) - 2 for k controls).
    :param qc: Circuit receiving the multiplexed rotation.
    :param angles: Rotation angles indexed by control-register value.
    :param controls: Control qubits with controls[0] as the least-significant bit.
    :param target: Target qubit receiving each Ry rotation.
    :param eps: Absolute threshold below which rotations and angle differences are pruned."""
    angles = np.asarray(angles, dtype=float)
    if angles.size == 0 or np.max(np.abs(angles)) < eps:
        return
    if len(controls) == 0:
        qc.ry(float(angles[0]), target)
        return
    half = angles.size // 2
    mean = (angles[:half] + angles[half:]) / 2  # part independent of the most-significant control
    delta = (angles[:half] - angles[half:]) / 2  # part that flips sign with the most-significant control
    if np.max(np.abs(delta)) < eps:
        apply_uniformly_controlled_ry(qc, mean, controls[:-1], target, eps)
        return
    apply_uniformly_controlled_ry(qc, mean, controls[:-1], target, eps)
    qc.cx(controls[-1], target)
    apply_uniformly_controlled_ry(qc, delta, controls[:-1], target, eps)
    qc.cx(controls[-1], target)


def apply_state_controlled_ry(qc, angle, controls, control_states, target, eps=1e-12):
    """Applies Ry(angle) to target when every control qubit matches its required state.
    :param qc: Circuit receiving the controlled rotation.
    :param angle: Rotation angle.
    :param controls: Control qubits.
    :param control_states: Required control values (0 or 1), aligned with controls.
    :param target: Target qubit receiving the rotation.
    :param eps: Absolute threshold below which the rotation is dropped."""
    if abs(angle) < eps:
        return
    control_state_value = sum(1 << j for j, state in enumerate(control_states) if state == 1)
    qc.append(RYGate(angle).control(len(controls), ctrl_state=control_state_value, annotated=True), controls + [target])


def colored_motzkin_circuit(num_sites, height_cap=None, linear_decoder_min_height=6, force_linear_decoder=False, eps=1e-12):
    """State-prep circuit for the s=2 colored Motzkin state, num_sites sites, on
    exactly 3 * num_sites data qubits with no ancillas.

    The open-bracket stack lives in a binary register in the idle data tail with
    a sentinel bit marking the height (see module docstring).  Per site, the
    height-conditioned rotations use either a multiplexed Ry over the stack
    window or a linear-cost height decoder into borrowed idle-tail qubits,
    whichever is cheaper.
    :param num_sites: Number of spin-2 sites in the Motzkin chain.
    :param height_cap: Maximum bracket height kept, or None for the exact state; fidelity is fidelity_of_cap(num_sites, height_cap).
    :param linear_decoder_min_height: Smallest stack window for which the linear decoder replaces the multiplexor.
    :param force_linear_decoder: Whether to use the linear decoder whenever there is room, regardless of window size.
    :param eps: Absolute threshold below which rotations are pruned.
    :return: Quantum circuit preparing the (capped) colored Motzkin state."""
    assert num_sites >= 1
    height_cap = num_sites // 2 if height_cap is None else height_cap
    assert height_cap >= 0
    counts = build_completion_counts(num_sites, height_cap)
    num_state_qubits = 3 * num_sites
    qc = QuantumCircuit(num_state_qubits, name=f"motzkin_s2_no_anc_num_sites{num_sites}_cap{height_cap}")

    u = lambda i: 3 * i  # up flag of site i
    d = lambda i: 3 * i + 1  # down flag
    c = lambda i: 3 * i + 2  # color bit
    stack_bit = lambda k: num_state_qubits - 1 - k  # stack-register bit k (k = 0 is LSB), idle tail

    qc.x(stack_bit(0))  # x = 1: empty stack (sentinel)

    for i in range(num_sites - 1):  # site num_sites - 1 handled separately below
        sites_left = num_sites - i  # remaining sites, including site i
        current_max_h = min(i, sites_left, height_cap)  # max possible height before site i
        stack_window = [stack_bit(k) for k in range(current_max_h + 1)]

        # the linear decoder borrows current_max_h + 1 flag qubits just below the stack;
        # the lowest one, stack_bit(2 * current_max_h + 1), must stay above the written sites
        has_borrow_room = (num_state_qubits - 2 - 2 * current_max_h) >= 3 * (i + 1)
        use_linear_decoder = has_borrow_room and (force_linear_decoder or current_max_h >= linear_decoder_min_height)

        if use_linear_decoder:
            # (1a) prefix flags: no_bits_above[h] = 1 iff every stack bit above h is 0,
            #      so (stack bit h, no_bits_above[h]) = (1, 1) identifies height h exactly;
            #      computed top-down with one anti-controlled Toffoli per level, then uncomputed
            no_bits_above = [stack_bit(current_max_h + 1 + j) for j in range(current_max_h + 1)]  # borrowed, |0>
            qc.x(no_bits_above[current_max_h])
            for h in range(current_max_h - 1, -1, -1):
                qc.append(XGate().control(2, ctrl_state=0b01), [no_bits_above[h + 1], stack_window[h + 1], no_bits_above[h]])
            for h in range(current_max_h + 1):  # up-amplitude rotation, one tap per height
                apply_state_controlled_ry(qc, up_step_angle(counts, sites_left, h, height_cap), [stack_window[h], no_bits_above[h]], [1, 1], u(i), eps)
            for h in range(1, current_max_h + 1):  # down-vs-flat rotation on the u_i = 0 branch
                apply_state_controlled_ry(qc, down_step_angle(counts, sites_left, h), [stack_window[h], no_bits_above[h], u(i)], [1, 1, 0], d(i), eps)
            for h in range(current_max_h):  # uncompute the flag chain
                qc.append(XGate().control(2, ctrl_state=0b01), [no_bits_above[h + 1], stack_window[h + 1], no_bits_above[h]])
            qc.x(no_bits_above[current_max_h])
        else:
            # (1b) up-amplitude rotation on u_i, multiplexed over the stack window;
            #      x = 0 never occurs, and the angle depends only on the leading-1 position
            angles_up = np.zeros(2 ** (current_max_h + 1))
            for stack_value in range(1, 2 ** (current_max_h + 1)):
                angles_up[stack_value] = up_step_angle(counts, sites_left, stack_value.bit_length() - 1, height_cap)
            apply_uniformly_controlled_ry(qc, angles_up, stack_window, u(i), eps)

            # (2b) down-vs-flat rotation on d_i, multiplexed over (x, u_i);
            #      angle 0 whenever u_i = 1 (upper half of the table) or h = 0
            angles_down = np.zeros(2 ** (current_max_h + 2))
            for stack_value in range(1, 2 ** (current_max_h + 1)):
                angles_down[stack_value] = down_step_angle(counts, sites_left, stack_value.bit_length() - 1)
            apply_uniformly_controlled_ry(qc, angles_down, stack_window + [u(i)], d(i), eps)

        # (3) fresh uniform color for an up step
        qc.ch(u(i), c(i))

        # (4) push, controlled on u_i:  x <- 2x + c_i  (capped shift chain)
        max_prepush_stack_top = min(i, num_sites - i - 2, height_cap - 1)  # highest occupied bit before the push
        for k in range(max_prepush_stack_top, -1, -1):  # controlled left shift (Fredkin chain)
            qc.cswap(u(i), stack_bit(k), stack_bit(k + 1))
        qc.ccx(u(i), c(i), stack_bit(0))  # bit 0 <- color

        # (5) pop, controlled on d_i:  c_i <- x mod 2 ;  x <- x >> 1
        if current_max_h >= 1:  # no down step at site 0
            qc.ccx(d(i), stack_bit(0), c(i))  # read the forced color
            qc.ccx(d(i), c(i), stack_bit(0))  # clear bit 0
            for k in range(current_max_h):  # controlled right shift
                qc.cswap(d(i), stack_bit(k), stack_bit(k + 1))

    # site num_sites - 1: height in {0, 1}; stack bits (1, 0) sit physically on the
    # site's own (down flag, color) qubits.  Height 1 with color col is x = (1, col),
    # already the encoding of a col-colored down step; height 0 is x = (0, 1), which
    # must become the flat encoding (0, 0): flip the color bit iff the down flag is 0.
    qc.x(d(num_sites - 1))
    qc.cx(d(num_sites - 1), c(num_sites - 1))
    qc.x(d(num_sites - 1))
    return qc


def target_indices(num_sites):
    """Little-endian basis indices of all 2-colored Motzkin words of length num_sites
    in the chosen encoding (qubit q contributes 2^q)."""
    idxs = []
    def rec(pos, stack, idx):
        if pos == num_sites:
            if not stack:
                idxs.append(idx)
            return
        if len(stack) > num_sites - pos:
            return
        b = 3 * pos
        rec(pos + 1, stack, idx)  # flat
        for col in (0, 1):  # up_col
            stack.append(col)
            rec(pos + 1, stack, idx | (1 << b) | (col << (b + 2)))
            stack.pop()
        if stack:  # down
            col = stack.pop()
            rec(pos + 1, stack, idx | (1 << (b + 1)) | (col << (b + 2)))
            stack.append(col)
    rec(0, [], 0)
    return idxs


def run_case(num_sites: int, height_cap: int | None, verify: bool) -> dict:
    """Prepares, transpiles, and optionally statevector-verifies a no-ancilla Motzkin circuit.
    :param num_sites: Number of spin-2 sites in the Motzkin chain.
    :param height_cap: Maximum bracket height kept, or None for the exact state.
    :param verify: Whether to compare the statevector fidelity against the full Motzkin state.
    :return: Dictionary containing circuit size, transpiled CX count and depth, and the analytic fidelity."""
    qc = colored_motzkin_circuit(num_sites, height_cap)
    tqc = transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=3)
    info = {"num_sites": num_sites, "qubits": qc.num_qubits, "cx": tqc.count_ops().get("cx", 0),
            "depth": tqc.depth(), "fidelity": fidelity_of_cap(num_sites, height_cap)}
    label = "exact" if height_cap is None or height_cap >= num_sites // 2 else f"height_cap={height_cap}"
    print(f"num_sites={num_sites} ({label}):  qubits = {info['qubits']},  CX after transpile = {info['cx']},  "
          f"depth = {info['depth']},  analytic fidelity = {info['fidelity']:.6f}")
    if verify:
        num_words = build_completion_counts(num_sites)[num_sites][0]
        idxs = np.array(target_indices(num_sites), dtype=np.int64)
        assert len(idxs) == num_words
        target_state = np.zeros(2 ** qc.num_qubits, dtype=np.float64)
        target_state[idxs] = 1 / np.sqrt(num_words)
        psi = Statevector(qc).data
        fidelity = abs(np.conj(psi) @ target_state) ** 2
        print(f"        statevector check: fidelity = {fidelity:.12f} (analytic {info['fidelity']:.12f})")
    return info


if __name__ == "__main__":
    # --- exact statevector verification (cheap, only run for num_sites <= 6) ---------
    print("== exact statevector verification ==")
    for num_sites in (2, 3, 4, 5, 6):
        run_case(num_sites, height_cap=None, verify=True)

    # --- transpiled resource estimates only (NO statevector) for larger num_sites ----
    print("\n== transpiled resource estimates (no statevector) ==")
    for num_sites in (8, 10, 12, 14, 16, 18):
        run_case(num_sites, height_cap=None, verify=False)

    # --- height-capped approximation trade-off at a fixed chain length ---------------
    print("\n== height-capped estimates at num_sites = 14 ==")
    for height_cap in (6, 5, 4, 3, 2, 1):
        run_case(14, height_cap, verify=False)
