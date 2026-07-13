"""
Prepares the spin-2 (2-colored) Motzkin state on 3 * num_sites data qubits
with an O(log num_sites)-qubit height counter.
================================================================================

Builds a site-by-site state-preparation circuit for the standard
3-qubits-per-site encoding.  A dynamic-programming table stores the number of
valid colored Motzkin completions for each remaining length and current height.
Those counts set the local up, down, and flat branch probabilities.

State layout
------------
The circuit stores bracket colors in a packed shift-register stack located in
the idle data tail.  Bits 0..h-1 contain the colors of currently open brackets,
with bit 0 as the top.  The current height h is stored separately in a binary
counter with ``ceil(log2(num_sites/2 + 1))`` ancilla qubits.

At each site, uniformly-controlled R_y rotations read the height counter and
prepare the next-step distribution from the completion counts.  An up step
chooses a fresh color, pushes it onto the color stack, and increments the
height counter.  A down step pops the top color into the site and decrements
the counter.  The final site copies the remaining height bit into the down flag
and returns the counter to |0>, so the output state lives entirely on the data
register.

Correctness invariant: on every basis path the counter equals the bracket
height, and every relative-phase gate is exact on the reachable support.  The
counter is returned to |0> at the final site, so it factorizes out and the data
qubits hold the pure Motzkin state.

Qubit budget: 3 * num_sites data qubits + num_height_qubits = ceil(log2(num_sites/2+1)) ancillas.

Requires: qiskit (tested with 2.4), numpy.
"""

import numpy as np
from numpy import ndarray
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector


def build_completion_counts(num_sites):
    """counts[sites_left][h] = # of 2-colored Motzkin completions of length sites_left from height h."""
    counts = [[0] * (num_sites + 2) for _ in range(num_sites + 1)]
    counts[0][0] = 1
    for sites_left in range(1, num_sites + 1):
        for h in range(num_sites + 1):
            counts[sites_left][h] = counts[sites_left-1][h] + 2 * counts[sites_left-1][h+1] + (counts[sites_left-1][h-1] if h > 0 else 0)
    return counts

def apply_uniformly_controlled_ry(qc: QuantumCircuit, angles: ndarray[float], controls: list[int], target: int, eps: float = 1e-10, care: ndarray[bool] = None):
    """Applies Ry(angles[j]) to target when controls encode j in little-endian order.
    :param qc: Circuit receiving the multiplexed rotation.
    :param angles: Rotation angles indexed by control-register value.
    :param controls: Control qubits with controls[0] as the least-significant bit.
    :param target: Target qubit receiving each Ry rotation.
    :param eps: Absolute threshold below which rotations and angle differences are pruned.
    :param care: Optional mask marking reachable control values; unreachable angles are chosen to maximize pruning."""
    assert angles.size == 2 ** len(controls)
    if care is not None:
        angles = fill_dont_cares(angles, care)
    if angles.size == 0 or np.max(np.abs(angles)) < eps:
        return
    if len(controls) == 0:
        qc.ry(angles[0], target)
        return
    wht = walsh_hadamard_transform(angles)
    applied_parity = 0
    for j in range(angles.size):
        gray_j = j ^ (j >> 1)
        theta = wht[gray_j]
        if abs(theta) < eps:
            continue
        pending = applied_parity ^ gray_j
        bit = 0
        while pending:
            if pending & 1:
                qc.cx(controls[bit], target)
            pending >>= 1
            bit += 1
        applied_parity = gray_j
        qc.ry(theta, target)
    bit = 0
    while applied_parity:
        if applied_parity & 1:
            qc.cx(controls[bit], target)
        applied_parity >>= 1
        bit += 1


def fill_dont_cares(angles: ndarray[float], care: ndarray[bool]) -> ndarray[float]:
    """Completes unused angle entries so the multiplexor prunes maximally.
    :param angles: Rotation angles indexed by control-register value.
    :param care: Mask marking reachable control-register values.
    :return: Angle table with unreachable entries chosen to zero as many control-dependent deltas as possible."""
    if not care.any():
        return np.zeros_like(angles)
    if angles.size == 1:
        return angles if care[0] else np.zeros(1)
    half = angles.size // 2
    lo, hi = angles[:half].copy(), angles[half:].copy()
    care_lo, care_hi = care[:half], care[half:]
    hi[care_lo & ~care_hi] = lo[care_lo & ~care_hi]
    lo[care_hi & ~care_lo] = hi[care_hi & ~care_lo]
    mean = (lo + hi) / 2
    delta = (lo - hi) / 2
    delta[~(care_lo | care_hi)] = 0
    mean = fill_dont_cares(mean, care_lo | care_hi)
    return np.concatenate([mean + delta, mean - delta])


def walsh_hadamard_transform(angles: ndarray[float]) -> ndarray[float]:
    """Computes the normalized Walsh-Hadamard transform of an angle table.
    :param angles: Angle table indexed by control-register value.
    :return: Normalized Walsh-Hadamard coefficients indexed by parity mask."""
    coefficients = angles.copy()
    width = 1
    while width < angles.size:
        for lo in range(0, angles.size, 2 * width):
            for j in range(lo, lo + width):
                coefficients[j], coefficients[j + width] = coefficients[j] + coefficients[j + width], coefficients[j] - coefficients[j + width]
        width *= 2
    coefficients /= angles.size
    return coefficients

def rp_ccx(qc: QuantumCircuit, control1: int, control2: int, target: int):
    """Applies a relative-phase CCX gate, which is almost identical to regular CCX, except it maps |101> -> -|101>,
    but it can be implemented with 3 CX instead of 6 CX for regular CCX.
    :param qc: Circuit receiving the gate sequence.
    :param control1: First control qubit.
    :param control2: Second control qubit.
    :param target: Target qubit."""
    qc.ry(np.pi / 4, target)
    qc.cx(control2, target)
    qc.ry(np.pi / 4, target)
    qc.cx(control1, target)
    qc.ry(-np.pi / 4, target)
    qc.cx(control2, target)
    qc.ry(-np.pi / 4, target)


def rp_cswap(qc: QuantumCircuit, control: int, q1: int, q2: int):
    """Applies a relative-phase cswap gate, which is almost identical to regular cswap, except it maps |111> -> -|111>,
    but it can be implemented with 5 CX instead of 7 CX for regular cswap.
    :param qc: Circuit receiving the gate sequence.
    :param control: Control qubit.
    :param q1: First swapped qubit.
    :param q2: Second swapped qubit."""
    qc.cx(q2, q1)
    rp_ccx(qc, control, q1, q2)
    qc.cx(q2, q1)


def controlled_height_step(direction: int, qc: QuantumCircuit, control: int, height_bits: list[int], ancillas: list[int]):
    """Applies one controlled step to a little-endian binary height counter.
    :param direction: Step direction, +1 for increment and -1 for decrement.
    :param qc: Circuit receiving the composed counter-update sub-circuit.
    :param control: Control qubit enabling the update.
    :param height_bits: Height-counter qubits in little-endian order.
    :param ancillas: Clean temporary qubits available for carry computation."""
    assert direction in (-1, 1), "direction must be +1 or -1"
    qubits = [control, *height_bits]
    if len(height_bits) >= 3:
        ancillas = ancillas[:len(height_bits) - 1]
        assert len(ancillas) == len(height_bits) - 1, "not enough clean ancillas for the carry chain"
        qubits += ancillas
    index = {qubit: j for j, qubit in enumerate(qubits)}
    subcircuit = QuantumCircuit(len(qubits))
    if len(height_bits) == 1:
        subcircuit.cx(index[control], index[height_bits[0]])
    elif len(height_bits) == 2:
        subcircuit.ccx(index[control], index[height_bits[0]], index[height_bits[1]])
        subcircuit.cx(index[control], index[height_bits[0]])
    else:
        carry = [(control, height_bits[0], ancillas[0])] + [(ancillas[j - 1], height_bits[j], ancillas[j]) for j in range(1, len(height_bits) - 1)]
        for control1, control2, target in carry:
            rp_ccx(subcircuit, index[control1], index[control2], index[target])
        subcircuit.cx(index[ancillas[len(height_bits) - 2]], index[height_bits[len(height_bits) - 1]])
        for j in range(len(height_bits) - 2, 0, -1):
            rp_ccx(subcircuit, index[carry[j][0]], index[carry[j][1]], index[carry[j][2]])
            subcircuit.cx(index[ancillas[j - 1]], index[height_bits[j]])
        rp_ccx(subcircuit, index[carry[0][0]], index[carry[0][1]], index[carry[0][2]])
        subcircuit.cx(index[control], index[height_bits[0]])
    qc.compose(subcircuit.inverse() if direction == -1 else subcircuit, qubits=qubits, inplace=True)


def colored_motzkin_circuit_ancilla(num_sites):
    """State-prep circuit for the s=2 colored Motzkin state, num_sites sites, on
    3 * num_sites data qubits + num_height_qubits = ceil(log2(num_sites/2+1)) height-counter ancillas.

    The color stack lives in the idle data tail: bits 0..h-1 hold the
    open-bracket colors (bit 0 = top of stack) and the height h itself lives
    only in the binary counter, so the branch rotations multiplex over
    O(log num_sites) qubits."""
    def clean_tail(i):
        """Returns data qubits guaranteed |0> on the support while site i is processed.
        :param i: Site index being processed.
        :return: Borrowable data-qubit indices above the written sites and below every possibly occupied stack color bit."""
        stack_span = min(max_h, i + 1, num_sites - i)
        return list(range(3 * (i + 1), num_state_qubits - stack_span))

    assert num_sites >= 1
    counts = build_completion_counts(num_sites)
    max_h = num_sites // 2
    num_height_qubits = max(1, max_h.bit_length())  # ceil(log2(max_h+1)) counter bits
    num_state_qubits = 3 * num_sites
    num_total_qubits = num_state_qubits + num_height_qubits
    qc = QuantumCircuit(num_total_qubits, name=f"motzkin_s2_anc_num_sites{num_sites}")

    u = lambda i: 3 * i  # up flag of site i
    d = lambda i: 3 * i + 1  # down flag
    c = lambda i: 3 * i + 2  # color bit
    stack = lambda k: num_state_qubits - 1 - k  # color-stack bit k (k=0 top), idle tail
    height = range(num_state_qubits, num_state_qubits + num_height_qubits)  # height counter bits (LSB first)

    # stack starts empty; counter starts at height 0
    for i in range(num_sites - 1):  # site num_sites - 1 handled separately below
        sites_left = num_sites - i  # remaining sites, including site i
        current_max_h = min(i, sites_left)  # max possible height before site i
        active_height_bits = list(height[:current_max_h.bit_length()])

        # (1) up-amplitude rotation on u_i, multiplexed over active height bits;
        #     counter values above current_max_h are unreachable -> free (unused)
        angles_up = np.zeros(2 ** len(active_height_bits))
        care_up = np.zeros(2 ** len(active_height_bits), dtype=bool)
        care_up[:current_max_h + 1] = True
        for h in range(current_max_h + 1):
            p = 2 * counts[sites_left-1][h+1] / counts[sites_left][h]  # P(up | height h)
            angles_up[h] = 2 * np.arcsin(np.sqrt(min(1, p)))
        apply_uniformly_controlled_ry(qc, angles_up, active_height_bits, u(i), care=care_up)

        # (2) down-vs-flat rotation on d_i, multiplexed over active height bits
        #     and u_i (most-significant control); angle 0 whenever u_i = 1 or h = 0
        angles_down = np.zeros(2 ** (len(active_height_bits) + 1))
        care_down = np.zeros(2 ** (len(active_height_bits) + 1), dtype=bool)
        care_down[:current_max_h + 1] = True
        care_down[2 ** len(active_height_bits):2 ** len(active_height_bits) + current_max_h + 1] = True
        for h in range(current_max_h + 1):
            if h >= 1:
                p = counts[sites_left-1][h-1] / (counts[sites_left-1][h] + counts[sites_left-1][h-1])  # P(down | not up)
                angles_down[h] = 2 * np.arcsin(np.sqrt(min(1, p)))
        apply_uniformly_controlled_ry(qc, angles_down, active_height_bits + [u(i)], d(i), care=care_down)

        # (3) fresh uniform color for an up step
        qc.ch(u(i), c(i))

        # (4) push, controlled on u_i:  shift colors up, write c_i on top,
        #     counter += 1.  Every Fredkin swaps into a just-vacated |0> slot
        #     on the u_i = 1 branch, so relative-phase gates are exact.
        max_prepush_stack_len = min(i, num_sites - i - 2)
        for k in range(max_prepush_stack_len - 1, -1, -1):  # controlled left shift
            rp_cswap(qc, u(i), stack(k), stack(k + 1))
        rp_ccx(qc, u(i), c(i), stack(0))  # top of stack <- color
        outgoing_height_bits = list(height[:min(i + 1, num_sites - i - 1).bit_length()])
        controlled_height_step(+1, qc, u(i), outgoing_height_bits, clean_tail(i))  # height h -> h+1

        # (5) pop, controlled on d_i:  c_i <- top color, shift colors down,
        #     counter -= 1.  c_i = 0 on every down branch, and each Fredkin
        #     again swaps into a vacated slot, so relative-phase gates are exact.
        if current_max_h >= 1:  # no down step at site 0
            rp_cswap(qc, d(i), stack(0), c(i))  # move out the forced color
            for k in range(current_max_h - 1):  # controlled right shift
                rp_cswap(qc, d(i), stack(k), stack(k + 1))
            controlled_height_step(-1, qc, d(i), active_height_bits, clean_tail(i))  # h -> h-1

    # site num_sites - 1: height in {0,1}; the top color already sits on c(num_sites - 1) (= stack
    # bit 0) and d(num_sites - 1) (= stack bit 1) is |0>, so the site only needs its
    # down flag copied out of the counter, which also cleans the counter.
    qc.cx(height[0], d(num_sites - 1))
    qc.cx(d(num_sites - 1), height[0])
    return qc


def target_indices(num_sites):
    """Little-endian basis indices of all 2-colored Motzkin words of length num_sites
    in the chosen encoding (qubit q contributes 2^q).  Ancilla qubits sit at
    higher indices and are 0, so these indices are also the full-register
    indices of the prepared state."""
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


def prepare_motzkin_state_info(num_sites: int, verify: bool) -> dict:
    """Prepares, transpiles, and optionally verifies an ancilla Motzkin circuit.
    :param num_sites: Number of spin-2 sites in the Motzkin chain.
    :param verify: Whether to compare the transpiled circuit statevector with the exact target state.
    :return: Dictionary containing circuit size, Motzkin count, transpiled CX count and depth, and verification data if requested."""
    qc = colored_motzkin_circuit_ancilla(num_sites)
    num_height_qubits = qc.num_qubits - 3 * num_sites
    num_words = build_completion_counts(num_sites)[num_sites][0]
    info = {"num_sites": num_sites, "qubits": qc.num_qubits, "ancillas": num_height_qubits, "num_words": num_words}
    tqc = transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=3)
    info["cx"] = tqc.count_ops().get("cx", 0)
    info["depth"] = tqc.depth()
    if verify:
        idxs = np.array(target_indices(num_sites), dtype=np.int64)
        assert len(idxs) == num_words
        target_state = np.zeros(2 ** qc.num_qubits, dtype=np.float64)
        target_state[idxs] = 1 / np.sqrt(num_words)
        psi = Statevector(tqc).data
        fidelity = abs(np.conj(psi) @ target_state) ** 2
        leak = 1 - float(np.sum(np.abs(psi[idxs]) ** 2))
        info["fidelity"] = fidelity
        info["leak"] = leak
    return info


def run_case(num_sites: int, verify: bool) -> dict:
    """Runs a Motzkin preparation case and prints the historical report format.
    :param num_sites: Number of spin-2 sites in the Motzkin chain.
    :param verify: Whether to compare the transpiled circuit statevector with the exact target state.
    :return: Dictionary containing circuit size, Motzkin count, transpiled CX count and depth, and verification data if requested."""
    info = prepare_motzkin_state_info(num_sites, verify)
    print(f"num_sites={num_sites}:  qubits = {info['qubits']} (=3 * num_sites + {info['ancillas']} anc),  "
          f"num_words = {info['num_words']} Motzkin words,  CX after transpile = {info['cx']},  "
          f"depth = {info['depth']}")
    if verify:
        print(f"        statevector check: fidelity = {info['fidelity']:.12f}, "
              f"leakage outside Motzkin (ancilla=0) subspace = {info['leak']:.2e}")
    return info


if __name__ == "__main__":
    # --- exact statevector verification (cheap, only run for num_sites <= 6) ---------
    print("== exact statevector verification (data qubits + ancilla=0) ==")
    run_case(2, verify=True)
    run_case(4, verify=True)
    run_case(6, verify=True)

    # --- transpiled resource estimates only (NO statevector) for larger num_sites ----
    print("\n== transpiled resource estimates (no statevector) ==")
    for num_sites in (8, 10, 12, 14, 16, 18):
        run_case(num_sites, verify=False)
