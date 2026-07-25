"""Defines reusable quantum-circuit synthesis and gate primitives."""

import numpy as np
from numpy import ndarray
from qiskit import QuantumCircuit
from qiskit.circuit.library import RCCXGate


def apply_uniformly_controlled_ry_prefix(circuit: QuantumCircuit, angles: ndarray[float], controls: list[int], target: int,
                                         eps: float = 1e-10) -> ndarray[float]:
    """Applies a multiplexed Ry whose unreachable suffix is free for depth-aware synthesis.
    :param circuit: Circuit receiving the multiplexed rotation, or None to only compute the effective angles.
    :param angles: Rotation angles for the reachable control-register prefix.
    :param controls: Control qubits with the least-significant bit first.
    :param target: Target qubit receiving each Ry rotation.
    :param eps: Absolute threshold below which rotations and differences are pruned.
    :return: Effective full angle vector implemented by the synthesis."""
    num_controls = len(controls)
    full_size = 1 << num_controls
    angles = np.asarray(angles, dtype=float)
    prefix_size = angles.size
    if prefix_size == 0 or np.max(np.abs(angles)) < eps:
        return np.zeros(full_size)
    if num_controls == 0:
        if circuit is not None:
            circuit.ry(angles[0], target)
        return np.array([angles[0]])
    half = 1 << (num_controls - 1)
    if prefix_size <= half:
        effective = apply_uniformly_controlled_ry_prefix(circuit, angles, controls[:-1], target, eps)
        return np.concatenate([effective, effective])
    low, high = angles[:half].copy(), angles[half:]
    delta_prefix = (low[:prefix_size - half] - high) / 2
    if delta_prefix.size == 0 or np.max(np.abs(delta_prefix)) < eps:
        effective = apply_uniformly_controlled_ry_prefix(circuit, low, controls[:-1], target, eps)
        return np.concatenate([effective, effective])
    if full_size <= half + 2 + prefix_multiplexor_cx_cost(prefix_size - half):
        padded = np.zeros(full_size)
        padded[:prefix_size] = angles
        if circuit is not None:
            apply_uniformly_controlled_ry_full(circuit, padded, controls, target, eps)
        return padded
    # Predict the delta sub-synthesis's effective angles with a circuit-free pass so the mean correction can be
    # emitted before the CX sandwich; that order transpiles to lower depth than emitting the delta first.
    effective_delta = apply_uniformly_controlled_ry_prefix(None, delta_prefix, controls[:-1], target, eps)
    mean = low - effective_delta
    if circuit is not None:
        apply_uniformly_controlled_ry_full(circuit, mean, controls[:-1], target, eps)
        circuit.cx(controls[-1], target)
        apply_uniformly_controlled_ry_prefix(circuit, delta_prefix, controls[:-1], target, eps)
        circuit.cx(controls[-1], target)
    return np.concatenate([mean + effective_delta, mean - effective_delta])


def prefix_multiplexor_cx_cost(num_valid_angles: int) -> int:
    """Predicts the CX cost of prefix-aware multiplexor synthesis.
    :param num_valid_angles: Number of reachable control-register values.
    :return: Predicted CX count of the do-not-care synthesis."""
    if num_valid_angles <= 1:
        return 0
    num_controls = (num_valid_angles - 1).bit_length()
    if num_valid_angles == 1 << num_controls:
        return 1 << num_controls
    half = 1 << (num_controls - 1)
    return min(1 << num_controls, half + 2 + prefix_multiplexor_cx_cost(num_valid_angles - half))


def apply_uniformly_controlled_ry_full(circuit: QuantumCircuit, angles: ndarray[float], controls: list[int], target: int, eps: float = 1e-10,
                                       care: ndarray[bool] = None):
    """Applies Ry(angles[j]) to a target controlled by a little-endian register.
    :param circuit: Circuit receiving the multiplexed rotation.
    :param angles: Rotation angles indexed by control-register value.
    :param controls: Control qubits with controls[0] as the least-significant bit.
    :param target: Target qubit receiving each Ry rotation.
    :param eps: Absolute threshold below which rotations and angle differences are pruned.
    :param care: Optional mask marking reachable control values."""
    assert angles.size == 2 ** len(controls)
    if care is not None:
        angles = fill_dont_cares(angles, care)
    if angles.size == 0 or np.max(np.abs(angles)) < eps:
        return
    if not controls:
        circuit.ry(angles[0], target)
        return
    coefficients = walsh_hadamard_transform(angles)
    applied_parity = 0
    for index in range(angles.size):
        gray_index = index ^ (index >> 1)
        angle = coefficients[gray_index]
        if abs(angle) < eps:
            continue
        pending = applied_parity ^ gray_index
        bit = 0
        while pending:
            if pending & 1:
                circuit.cx(controls[bit], target)
            pending >>= 1
            bit += 1
        applied_parity = gray_index
        circuit.ry(angle, target)
    bit = 0
    while applied_parity:
        if applied_parity & 1:
            circuit.cx(controls[bit], target)
        applied_parity >>= 1
        bit += 1


def fill_dont_cares(angles: ndarray[float], care: ndarray[bool]) -> ndarray[float]:
    """Completes unused angle entries so the multiplexor prunes maximally.
    :param angles: Rotation angles indexed by control-register value.
    :param care: Mask marking reachable control-register values.
    :return: Angle table with unreachable entries selected for maximal pruning."""
    if not care.any():
        return np.zeros_like(angles)
    if angles.size == 1:
        return angles if care[0] else np.zeros(1)
    half = angles.size // 2
    low, high = angles[:half].copy(), angles[half:].copy()
    care_low, care_high = care[:half], care[half:]
    high[care_low & ~care_high] = low[care_low & ~care_high]
    low[care_high & ~care_low] = high[care_high & ~care_low]
    mean = (low + high) / 2
    delta = (low - high) / 2
    delta[~(care_low | care_high)] = 0
    mean = fill_dont_cares(mean, care_low | care_high)
    return np.concatenate([mean + delta, mean - delta])


def walsh_hadamard_transform(angles: ndarray[float]) -> ndarray[float]:
    """Computes the normalized Walsh-Hadamard transform of an angle table.
    :param angles: Angle table indexed by control-register value.
    :return: Normalized Walsh-Hadamard coefficients indexed by parity mask."""
    coefficients = angles.copy()
    width = 1
    while width < angles.size:
        for low in range(0, angles.size, 2 * width):
            for index in range(low, low + width):
                coefficients[index], coefficients[index + width] = coefficients[index] + coefficients[index + width], \
                    coefficients[index] - coefficients[index + width]
        width *= 2
    coefficients /= angles.size
    return coefficients


def rp_cswap(circuit: QuantumCircuit, control: int, qubit1: int, qubit2: int):
    """Applies a five-CX relative-phase controlled swap.
    :param circuit: Circuit receiving the gate sequence.
    :param control: Qubit enabling the swap.
    :param qubit1: First swapped qubit.
    :param qubit2: Second swapped qubit."""
    circuit.cx(qubit2, qubit1)
    rp_ccx(circuit, control, qubit1, qubit2)
    circuit.cx(qubit2, qubit1)


def clean_carry_controlled_increment(circuit: QuantumCircuit, control: int, register_qubits: list[int], ancillas: list[int], direction: int = 1):
    """Applies a depth-optimized controlled +/-1 through a clean relative-phase carry chain.
    :param circuit: Circuit receiving the counter update.
    :param control: Qubit enabling the update.
    :param register_qubits: Counter qubits in little-endian order.
    :param ancillas: Clean temporary qubits used for the carry chain.
    :param direction: Step direction, +1 for increment and -1 for decrement."""
    assert direction in (-1, 1), "direction must be +1 or -1"
    if not register_qubits:
        return
    if len(register_qubits) == 1:
        circuit.cx(control, register_qubits[0])
        return
    if len(ancillas) < len(register_qubits) - 1:
        # The carry chain needs one clean ancilla per carry; without them fall back to the ancilla-frugal step.
        controlled_counter_step(circuit, control, register_qubits, ancillas, direction)
        return
    carries = ancillas[:len(register_qubits) - 1]
    qubits = [control, *register_qubits, *carries]
    indices = {qubit: index for index, qubit in enumerate(qubits)}
    subcircuit = QuantumCircuit(len(qubits))
    rccx, rccx_inverse = RCCXGate(), RCCXGate().inverse()
    subcircuit.append(rccx, [indices[control], indices[register_qubits[0]], indices[carries[0]]])
    for index in range(1, len(register_qubits) - 1):
        subcircuit.append(rccx, [indices[carries[index - 1]], indices[register_qubits[index]], indices[carries[index]]])
    for index in range(len(register_qubits) - 1, 0, -1):
        subcircuit.cx(indices[carries[index - 1]], indices[register_qubits[index]])
        parent = indices[carries[index - 2]] if index >= 2 else indices[control]
        subcircuit.append(rccx_inverse, [parent, indices[register_qubits[index - 1]], indices[carries[index - 1]]])
    subcircuit.cx(indices[control], indices[register_qubits[0]])
    circuit.compose(subcircuit.inverse() if direction == -1 else subcircuit, qubits=qubits, inplace=True)


def controlled_counter_step(circuit: QuantumCircuit, control: int, register_qubits: list[int], ancillas: list[int], direction: int = 1):
    """Applies one controlled step to a little-endian binary counter.
    :param circuit: Circuit receiving the counter update.
    :param control: Qubit enabling the update.
    :param register_qubits: Counter qubits in little-endian order.
    :param ancillas: Clean temporary qubits available for carry computation.
    :param direction: Step direction, +1 for increment and -1 for decrement."""
    assert direction in (-1, 1), "direction must be +1 or -1"
    qubits = [control, *register_qubits]
    if len(register_qubits) >= 3:
        ancillas = ancillas[:len(register_qubits) - 1]
        assert len(ancillas) == len(register_qubits) - 1, "not enough clean ancillas for the carry chain"
        qubits += ancillas
    indices = {qubit: index for index, qubit in enumerate(qubits)}
    subcircuit = QuantumCircuit(len(qubits))
    if len(register_qubits) == 1:
        subcircuit.cx(indices[control], indices[register_qubits[0]])
    elif len(register_qubits) == 2:
        subcircuit.ccx(indices[control], indices[register_qubits[0]], indices[register_qubits[1]])
        subcircuit.cx(indices[control], indices[register_qubits[0]])
    else:
        carries = [(control, register_qubits[0], ancillas[0])] + \
            [(ancillas[index - 1], register_qubits[index], ancillas[index]) for index in range(1, len(register_qubits) - 1)]
        for control1, control2, target in carries:
            rp_ccx(subcircuit, indices[control1], indices[control2], indices[target])
        subcircuit.cx(indices[ancillas[len(register_qubits) - 2]], indices[register_qubits[len(register_qubits) - 1]])
        for index in range(len(register_qubits) - 2, 0, -1):
            rp_ccx(subcircuit, indices[carries[index][0]], indices[carries[index][1]], indices[carries[index][2]])
            subcircuit.cx(indices[ancillas[index - 1]], indices[register_qubits[index]])
        rp_ccx(subcircuit, indices[carries[0][0]], indices[carries[0][1]], indices[carries[0][2]])
        subcircuit.cx(indices[control], indices[register_qubits[0]])
    circuit.compose(subcircuit.inverse() if direction == -1 else subcircuit, qubits=qubits, inplace=True)


def rp_ccx(circuit: QuantumCircuit, control1: int, control2: int, target: int):
    """Applies a three-CX relative-phase CCX.
    :param circuit: Circuit receiving the gate sequence.
    :param control1: First control qubit.
    :param control2: Second control qubit.
    :param target: Target qubit."""
    circuit.s(target)
    circuit.append(RCCXGate(), [control1, control2, target])
    circuit.sdg(target)
