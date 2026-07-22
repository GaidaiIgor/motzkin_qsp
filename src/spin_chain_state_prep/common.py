"""Shares circuit machinery and target enumeration for walk-state preparation.
================================================================================

Functions used by the colored Motzkin and Fredkin state-preparation circuits:
Motzkin completion counting and target-basis enumeration, two uniformly
controlled R_y syntheses, relative-phase CCX / CSWAP gates, height-counter
steps, packed color-stack updates, and transpile-and-verify reporting.

Requires: qiskit (tested with 2.4), numpy."""

from collections.abc import Callable

import numpy as np
from numpy import ndarray
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import RCCXGate
from qiskit.quantum_info import Statevector


def motzkin_target_indices(num_sites: int) -> list[int]:
    """Returns little-endian basis indices of all 2-colored Motzkin words in the shared 3-qubit site encoding.
    :param num_sites: Number of spin-2 sites in the Motzkin chain.
    :return: Basis indices whose encoded words are balanced and color matched."""
    def rec(pos: int, stack: list[int], idx: int):
        """Adds valid encoded Motzkin words through a depth-first traversal.
        :param pos: Index of the next site to encode.
        :param stack: Colors of unmatched up steps in traversal order.
        :param idx: Little-endian basis index encoded so far."""
        if pos == num_sites:
            if not stack:
                indices.append(idx)
            return
        if len(stack) > num_sites - pos:
            return
        bit = 3 * pos
        rec(pos + 1, stack, idx)
        for color in (0, 1):
            stack.append(color)
            rec(pos + 1, stack, idx | (1 << bit) | (color << (bit + 2)))
            stack.pop()
        if stack:
            color = stack.pop()
            rec(pos + 1, stack, idx | (1 << (bit + 1)) | (color << (bit + 2)))
            stack.append(color)

    indices = []
    rec(0, [], 0)
    return indices


def build_motzkin_completion_counts(num_sites: int, height_cap: int = None) -> list[list[int]]:
    """Builds counts[sites_left][height] for 2-colored Motzkin completions bounded by a maximum height.
    :param num_sites: Number of spin-2 sites in the Motzkin chain.
    :param height_cap: Maximum bracket height, or None to use the largest height reachable by a balanced word.
    :return: Completion-count table indexed by remaining sites and current height."""
    max_height = num_sites // 2 if height_cap is None else height_cap
    counts = [[0] * (max_height + 2) for _ in range(num_sites + 1)]
    counts[0][0] = 1
    for sites_left in range(1, num_sites + 1):
        for height in range(max_height + 1):
            counts[sites_left][height] = counts[sites_left - 1][height]
            if height < max_height:
                counts[sites_left][height] += 2 * counts[sites_left - 1][height + 1]
            if height:
                counts[sites_left][height] += counts[sites_left - 1][height - 1]
    return counts


def motzkin_up_step_angle(counts: list[list[int]], sites_left: int, height: int, height_cap: int) -> float:
    """Computes the Ry angle encoding the conditional probability of a colored Motzkin up step.
    :param counts: Motzkin completion-count table.
    :param sites_left: Remaining sites, including the current one.
    :param height: Current bracket height.
    :param height_cap: Maximum allowed bracket height.
    :return: Rotation angle encoding the up-step probability, or zero when the step is impossible."""
    if counts[sites_left][height] == 0 or height == height_cap:
        return 0
    probability = 2 * counts[sites_left - 1][height + 1] / counts[sites_left][height]
    return 2 * np.arcsin(np.sqrt(min(1, probability)))


def motzkin_down_step_angle(counts: list[list[int]], sites_left: int, height: int) -> float:
    """Computes the Ry angle encoding a Motzkin down step conditioned on not taking an up step.
    :param counts: Motzkin completion-count table.
    :param sites_left: Remaining sites, including the current one.
    :param height: Current bracket height.
    :return: Rotation angle encoding the conditional down-step probability, or zero when impossible."""
    if height == 0:
        return 0
    total = counts[sites_left - 1][height] + counts[sites_left - 1][height - 1]
    if total == 0:
        return 0
    probability = counts[sites_left - 1][height - 1] / total
    return 2 * np.arcsin(np.sqrt(min(1, probability)))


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


def apply_recursive_uniformly_controlled_ry(qc: QuantumCircuit, angles: ndarray[float], controls: list[int], target: int, eps: float = 1e-12):
    """Applies a recursively decomposed multiplexed Ry while pruning degenerate angle branches.
    :param qc: Circuit receiving the multiplexed rotation.
    :param angles: Rotation angles indexed by control-register value.
    :param controls: Control qubits with controls[0] as the least-significant bit.
    :param target: Target qubit receiving each Ry rotation.
    :param eps: Absolute threshold below which rotations and angle differences are pruned."""
    angles = np.asarray(angles, dtype=float)
    if angles.size == 0 or np.max(np.abs(angles)) < eps:
        return
    if not controls:
        qc.ry(angles[0], target)
        return
    half = angles.size // 2
    mean = (angles[:half] + angles[half:]) / 2
    delta = (angles[:half] - angles[half:]) / 2
    if np.max(np.abs(delta)) < eps:
        apply_recursive_uniformly_controlled_ry(qc, mean, controls[:-1], target, eps)
        return
    apply_recursive_uniformly_controlled_ry(qc, mean, controls[:-1], target, eps)
    qc.cx(controls[-1], target)
    apply_recursive_uniformly_controlled_ry(qc, delta, controls[:-1], target, eps)
    qc.cx(controls[-1], target)


def rp_ccx(qc: QuantumCircuit, control1: int, control2: int, target: int):
    """Applies a relative-phase CCX gate, which is almost identical to regular CCX, except it maps |101> -> -|101>,
    but it can be implemented with 3 CX instead of 6 CX for regular CCX.
    :param qc: Circuit receiving the gate sequence.
    :param control1: First control qubit.
    :param control2: Second control qubit.
    :param target: Target qubit."""
    qc.s(target)
    qc.append(RCCXGate(), [control1, control2, target])
    qc.sdg(target)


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


def controlled_height_step(qc: QuantumCircuit, control: int, height_bits: list[int], ancillas: list[int], direction: int = 1):
    """Applies one controlled step to a little-endian binary height counter.
    :param qc: Circuit receiving the composed counter-update sub-circuit.
    :param control: Control qubit enabling the update.
    :param height_bits: Height-counter qubits in little-endian order.
    :param ancillas: Clean temporary qubits available for carry computation.
    :param direction: Step direction, +1 for increment and -1 for decrement."""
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


def update_height(qc: QuantumCircuit, up_control: int, down_control: int, outgoing_height_bits: list[int], active_height_bits: list[int],
                  borrowed_ancillas: list[int], controlled_increment: Callable = controlled_height_step):
    """Updates a binary height counter by +1 on an up step and -1 on a down step through one controlled increment.
    :param qc: Circuit receiving the counter update.
    :param up_control: Qubit indicating an up step.
    :param down_control: Qubit indicating a down step.
    :param outgoing_height_bits: Counter bits needed after the current step, in little-endian order.
    :param active_height_bits: Counter bits that can be active before the current step, in little-endian order.
    :param borrowed_ancillas: Clean temporary qubits available for carry computation.
    :param controlled_increment: Controlled-increment implementation used for the carry computation."""
    if not active_height_bits:
        controlled_increment(qc, up_control, outgoing_height_bits, borrowed_ancillas)
        return
    updated_height_bits = outgoing_height_bits if len(outgoing_height_bits) >= len(active_height_bits) else active_height_bits
    for bit in updated_height_bits:
        qc.cx(down_control, bit)
    qc.cx(up_control, down_control)
    controlled_increment(qc, down_control, updated_height_bits, borrowed_ancillas)
    qc.cx(up_control, down_control)
    for bit in updated_height_bits:
        qc.cx(down_control, bit)


def push_color_stack(qc: QuantumCircuit, control: int, color_qubit: int, stack_qubits: list[int]):
    """Pushes a copy of a color qubit onto the packed color stack, controlled on one qubit.
    On the control = 1 branch every swap moves a color into a just-vacated |0> slot and the new top slot is |0>,
    so the relative-phase gates are exact.
    :param qc: Circuit receiving the push sub-circuit.
    :param control: Control qubit enabling the push (the up flag).
    :param color_qubit: Qubit whose color is copied to the top of the stack.
    :param stack_qubits: Stack qubits with stack_qubits[0] as the top; must cover the maximum stack occupancy after the push."""
    for k in range(len(stack_qubits) - 2, -1, -1):  # controlled shift away from the top
        rp_cswap(qc, control, stack_qubits[k], stack_qubits[k + 1])
    rp_ccx(qc, control, color_qubit, stack_qubits[0])  # top of stack <- color


def pop_color_stack(qc: QuantumCircuit, control: int, color_qubit: int, stack_qubits: list[int]):
    """Pops the top stack color into a color qubit, controlled on one qubit.
    The color qubit must be |0> on the control = 1 branch and every swap moves a color into a just-vacated slot,
    so the relative-phase gates are exact.
    :param qc: Circuit receiving the pop sub-circuit.
    :param control: Control qubit enabling the pop (the down flag).
    :param color_qubit: Qubit receiving the popped color; |0> whenever control = 1.
    :param stack_qubits: Stack qubits with stack_qubits[0] as the top; must cover the maximum stack occupancy before the pop."""
    rp_cswap(qc, control, stack_qubits[0], color_qubit)  # move out the forced color
    for k in range(len(stack_qubits) - 1):  # controlled shift toward the top
        rp_cswap(qc, control, stack_qubits[k], stack_qubits[k + 1])


def prepare_walk_state_info(qc: QuantumCircuit, num_sites: int, num_data_qubits: int, num_words: int, target_index_list: list[int]) -> dict[str, int | float]:
    """Transpiles a walk-state preparation circuit and optionally verifies its statevector against the target superposition.
    :param qc: State-preparation circuit with the data qubits at indices below num_data_qubits and ancillas above.
    :param num_sites: Number of chain sites, recorded in the report.
    :param num_data_qubits: Number of data qubits holding the prepared state.
    :param num_words: Number of walk words in the target uniform superposition.
    :param target_index_list: Little-endian basis indices of the target words, or None to skip statevector verification.
    :return: Dictionary containing circuit size, word count, transpiled CX count and depth, and verification data if requested."""
    info = {"num_sites": num_sites, "qubits": qc.num_qubits, "ancillas": qc.num_qubits - num_data_qubits, "num_words": num_words}
    tqc = transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=3)
    info["cx"] = tqc.count_ops().get("cx", 0)
    info["depth"] = tqc.depth()
    if target_index_list is not None:
        idxs = np.array(target_index_list, dtype=np.int64)
        assert len(idxs) == num_words
        target_state = np.zeros(2 ** qc.num_qubits, dtype=np.float64)
        target_state[idxs] = 1 / np.sqrt(num_words)
        psi = Statevector(tqc).data
        info["fidelity"] = abs(np.conj(psi) @ target_state) ** 2
        info["leak"] = 1 - float(np.sum(np.abs(psi[idxs]) ** 2))
    return info
