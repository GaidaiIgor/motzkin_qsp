"""Tests the gate primitives and exact-state guarantees of the optimized ancilla Motzkin circuit."""

from __future__ import annotations

from unittest import TestCase, main as unittest_main

import numpy as np
from numpy import ndarray
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

from spin_chain_state_prep.common import apply_uniformly_controlled_ry_full, apply_uniformly_controlled_ry_prefix, controlled_counter_step, rp_ccx, \
    rp_cswap
from spin_chain_state_prep.preparation import ColoredMotzkinPrep, MotzkinCXPrep, MotzkinLayout, get_motzkin_circuit


class TestRelativePhaseGates(TestCase):
    """Checks that relative-phase gates deviate from their exact versions only on the advertised inputs."""

    def test_rp_ccx_matches_toffoli_up_to_single_phase(self):
        """Verifies the relative-phase CCX equals CCX except a -1 phase on |control1, control2, target> = |1, 0, 1>."""
        circuit = QuantumCircuit(3)
        rp_ccx(circuit, 0, 1, 2)
        deviations = permutation_phase_deviations(self, Operator(circuit).data, toffoli_permutation())
        self.assertEqual(deviations, {0b101: -1})

    def test_rp_cswap_matches_fredkin_up_to_single_phase(self):
        """Verifies the relative-phase Fredkin equals CSWAP except a -1 phase on |control, q1, q2> = |1, 1, 1>."""
        circuit = QuantumCircuit(3)
        rp_cswap(circuit, 0, 1, 2)
        deviations = permutation_phase_deviations(self, Operator(circuit).data, fredkin_permutation())
        self.assertEqual(deviations, {0b111: -1})


class TestMultiplexedRotation(TestCase):
    """Checks the Gray-code and prefix-aware uniformly-controlled Ry syntheses."""

    def test_matches_block_diagonal_rotations(self):
        """Verifies each control value receives exactly its Ry angle."""
        generator = np.random.default_rng(7)
        for control_count in range(6):
            with self.subTest(control_count=control_count):
                angles = generator.uniform(-np.pi, np.pi, 2 ** control_count)
                circuit = QuantumCircuit(control_count + 1)
                apply_uniformly_controlled_ry_full(circuit, angles, list(range(control_count)), control_count)
                assert_multiplexed_rotation_blocks(self, Operator(circuit).data, angles, control_count)

    def test_prefix_synthesis_realizes_reachable_angles(self):
        """Verifies the prefix-aware synthesis implements its reported effective table and matches the requested reachable angles."""
        generator = np.random.default_rng(13)
        for control_count in range(6):
            for prefix_size in range(1, 2 ** control_count + 1):
                with self.subTest(control_count=control_count, prefix_size=prefix_size):
                    angles = generator.uniform(-np.pi, np.pi, prefix_size)
                    circuit = QuantumCircuit(control_count + 1)
                    effective = apply_uniformly_controlled_ry_prefix(circuit, angles, list(range(control_count)), control_count)
                    assert_multiplexed_rotation_blocks(self, Operator(circuit).data, effective, control_count)
                    self.assertLess(np.max(np.abs(effective[:prefix_size] - angles)), 1e-9)

    def test_gray_code_cost_bound(self):
        """Verifies the CX count never exceeds the optimal dense bound of 2^k."""
        generator = np.random.default_rng(11)
        for control_count in range(1, 6):
            angles = generator.uniform(-np.pi, np.pi, 2 ** control_count)
            circuit = QuantumCircuit(control_count + 1)
            apply_uniformly_controlled_ry_full(circuit, angles, list(range(control_count)), control_count)
            cx_count = sum(1 for instruction in circuit.data if instruction.operation.name == "cx")
            self.assertLessEqual(cx_count, 2 ** control_count)


class TestControlledCounterStep(TestCase):
    """Checks the controlled height increment and decrement, both over a carry chain and without one."""

    def test_controlled_counter_step_matches_modular_step(self):
        """Verifies controlled +/-1 mod 2^w on every height value, with any ancillas returned to zero.
        A step given no clean qubits to carry through runs as a ladder of multi-controlled gates instead, which owes the
        same modular step, so the step is checked with the carries and without them."""
        for num_height_qubits in range(1, 6):
            for direction in (-1, 1):
                for carries in (True, False):
                    with self.subTest(num_height_qubits=num_height_qubits, direction=direction, carries=carries):
                        ancilla_count = max(0, num_height_qubits - 1) if carries else 0
                        circuit = QuantumCircuit(1 + num_height_qubits + ancilla_count)
                        controlled_counter_step(circuit, 0, list(range(1, 1 + num_height_qubits)),
                                                list(range(1 + num_height_qubits, circuit.num_qubits)), direction)
                        matrix = Operator(circuit).data
                        for control_value in (0, 1):
                            for height_value in range(2 ** num_height_qubits):
                                input_index = control_value | (height_value << 1)
                                expected_height = (height_value + direction * control_value) % 2 ** num_height_qubits
                                expected_index = control_value | (expected_height << 1)
                                self.assertAlmostEqual(abs(matrix[expected_index, input_index] - 1), 0, places=9)

    def test_bidirectional_height_update_is_phase_clean(self):
        """Verifies the shared up/down height update on every reachable control and counter value.
        The update reads its step qubits off the site being prepared, so one prepared site places them on qubits three
        and four, and anything past the first site selects the bidirectional form over the plain first increment."""
        preparation = MotzkinCXPrep()
        prepared_sites = 1
        for register_width in range(1, 6):
            num_qubits = 2 * register_width + 4
            register_bits = list(range(5, register_width + 5))
            ancillas = list(range(register_width + 5, num_qubits))
            layout = MotzkinLayout(2, prepared_sites, [3, 4, 5], [], register_bits, ancillas)
            for up_control, down_control, change in ((0, 0, 0), (1, 0, 1), (0, 1, -1)):
                for register_value in range(2 ** register_width):
                    with self.subTest(register_width=register_width, up_control=up_control, down_control=down_control, register_value=register_value):
                        steps = [0, 0, 0, up_control, down_control]
                        counter = [(register_value >> bit) & 1 for bit in range(register_width)]
                        circuit = basis_circuit(num_qubits, steps + counter + [0] * len(ancillas))
                        preparation.update_height(circuit, layout)
                        expected_value = (register_value + change) % 2 ** register_width
                        expected_counter = [(expected_value >> bit) & 1 for bit in range(register_width)]
                        expected_bits = steps + expected_counter + [0] * len(ancillas)
                        expected_index = sum(bit << qubit for qubit, bit in enumerate(expected_bits))
                        self.assertLess(abs(Statevector(circuit).data[expected_index] - 1), 1e-10)


class TestExactPreparationBeyondDenseRange(TestCase):
    """Checks the full circuit on chain lengths too wide for dense statevector simulation."""

    def test_exact_uniform_support_up_to_ten_sites(self):
        """Verifies exact support and uniform positive amplitudes via sparse simulation for num_sites = 7..10."""
        for num_sites in range(7, 11):
            with self.subTest(num_sites=num_sites):
                circuit = get_motzkin_circuit(num_sites, "cx")
                basis_indices, amplitudes = sparse_simulate(circuit)
                order = np.argsort(basis_indices)
                basis_indices, amplitudes = basis_indices[order], amplitudes[order]
                expected_indices = np.array(sorted(ColoredMotzkinPrep.target_indices(num_sites)), dtype=int)
                self.assertTrue(np.array_equal(basis_indices, expected_indices))
                num_words = ColoredMotzkinPrep.build_completion_counts(num_sites)[num_sites][0]
                self.assertLess(np.max(np.abs(amplitudes - 1 / np.sqrt(num_words))), 1e-10)

    def test_borrowed_counter_teardown_prepares_exact_state(self):
        """Verifies the chain that tears a borrowed counter down against the stack has exact support and uniform positive amplitudes.
        The zero-controlled gate the assertion looks for is the teardown's, so it also pins the length as one that
        borrows a counter at all rather than reading every height off the stack."""
        num_sites = 12
        circuit = get_motzkin_circuit(num_sites, "qubits")
        self.assertIn("ccx_o0", circuit.count_ops())
        basis_indices, amplitudes = sparse_simulate(circuit)
        order = np.argsort(basis_indices)
        basis_indices, amplitudes = basis_indices[order], amplitudes[order]
        expected_indices = np.array(sorted(ColoredMotzkinPrep.target_indices(num_sites)), dtype=int)
        self.assertTrue(np.array_equal(basis_indices, expected_indices))
        self.assertLess(np.max(np.abs(amplitudes - 1 / np.sqrt(expected_indices.size))), 1e-10)


def basis_circuit(num_qubits: int, bits: list[int]) -> QuantumCircuit:
    """Builds a computational-basis circuit from a little-endian bit list.
    :param num_qubits: Number of qubits in the circuit.
    :param bits: Initial bit value for each qubit.
    :return: Quantum circuit preparing the requested basis state."""
    circuit = QuantumCircuit(num_qubits)
    for qubit, bit in enumerate(bits):
        if bit:
            circuit.x(qubit)
    return circuit


def toffoli_permutation() -> ndarray[int]:
    """Builds the CCX permutation on basis indices with control1 = bit0, control2 = bit1, target = bit2.
    :return: Length-8 array mapping input index to output index."""
    return np.array([index ^ (4 if (index & 1 and index & 2) else 0) for index in range(8)])


def fredkin_permutation() -> ndarray[int]:
    """Builds the CSWAP permutation on basis indices with control = bit0, q1 = bit1, q2 = bit2.
    :return: Length-8 array mapping input index to output index."""
    permutation = []
    for index in range(8):
        control, q1, q2 = index & 1, (index >> 1) & 1, (index >> 2) & 1
        if control:
            q1, q2 = q2, q1
        permutation.append(control | (q1 << 1) | (q2 << 2))
    return np.array(permutation)


def permutation_phase_deviations(test_case: TestCase, matrix: ndarray[complex], permutation: ndarray[int]) -> dict[int, complex]:
    """Checks a unitary is the given basis permutation up to phases and collects the non-unit phases.
    :param test_case: Test case that receives the assertions.
    :param matrix: Unitary matrix to check.
    :param permutation: Expected mapping of input basis index to output basis index.
    :return: Dictionary of input index to (rounded) phase for every non-unit phase."""
    deviations = {}
    for input_index in range(len(permutation)):
        column = matrix[:, input_index]
        output_index = int(np.argmax(np.abs(column)))
        test_case.assertEqual(output_index, int(permutation[input_index]))
        phase = column[output_index]
        test_case.assertAlmostEqual(abs(phase), 1, places=10)
        if abs(phase - 1) > 1e-10:
            deviations[input_index] = complex(round(phase.real), round(phase.imag))
    return deviations


def assert_multiplexed_rotation_blocks(test_case: TestCase, matrix: ndarray[complex], angles: ndarray[float], control_count: int):
    """Asserts a unitary acts as Ry(angles[j]) on the target for every control value |j>.
    :param test_case: Test case that receives the assertions.
    :param matrix: Unitary on control_count + 1 qubits with the target as the top qubit.
    :param angles: Rotation angle per control value.
    :param control_count: Number of control qubits."""
    target_bit = 1 << control_count
    for control_value in range(2 ** control_count):
        low, high = control_value, control_value | target_bit
        block = np.array([[matrix[low, low], matrix[low, high]], [matrix[high, low], matrix[high, high]]])
        half_angle = angles[control_value] / 2
        expected = np.array([[np.cos(half_angle), -np.sin(half_angle)], [np.sin(half_angle), np.cos(half_angle)]])
        test_case.assertLess(np.max(np.abs(block - expected)), 1e-9)


def sparse_simulate(circuit: QuantumCircuit, prune: float = 1e-13) -> tuple[ndarray[int], ndarray[complex]]:
    """Simulates the optimized preparation gates exactly on their sparse support.
    :param circuit: Circuit built from the supported real gates only.
    :param prune: Amplitude magnitude below which branches are dropped.
    :return: Basis indices with nonzero amplitude and their amplitudes."""
    basis_indices = np.array([0], dtype=int)
    amplitudes = np.array([1], dtype=complex)
    for instruction in circuit.data:
        name = instruction.operation.name
        qubits = [circuit.find_bit(bit).index for bit in instruction.qubits]
        if name == "x":
            basis_indices = basis_indices ^ (1 << qubits[0])
        elif name.split("_o")[0] in ("cx", "ccx", "mcx"):
            # One branch serves every width of controlled X, and the control state serves the patterns of zero controls.
            target_mask = 1 << qubits[-1]
            hit = np.ones(basis_indices.size, dtype=bool)
            for index, qubit in enumerate(qubits[:-1]):
                hit &= ((basis_indices & (1 << qubit)) != 0) == (instruction.operation.ctrl_state >> index & 1)
            basis_indices = np.where(hit, basis_indices ^ target_mask, basis_indices)
        elif name == "swap":
            qubit_1_mask, qubit_2_mask = 1 << qubits[0], 1 << qubits[1]
            hit = ((basis_indices & qubit_1_mask) != 0) != ((basis_indices & qubit_2_mask) != 0)
            basis_indices = np.where(hit, basis_indices ^ qubit_1_mask ^ qubit_2_mask, basis_indices)
        elif name == "cswap":
            control_mask, qubit_1_mask, qubit_2_mask = (1 << qubit for qubit in qubits)
            hit = ((basis_indices & control_mask) != 0) & (((basis_indices & qubit_1_mask) != 0) != ((basis_indices & qubit_2_mask) != 0))
            basis_indices = np.where(hit, basis_indices ^ qubit_1_mask ^ qubit_2_mask, basis_indices)
        elif name == "rccx":
            mask_1, mask_2, target_mask = (1 << qubit for qubit in qubits)
            control_1, control_2, target = ((basis_indices & mask) != 0 for mask in (mask_1, mask_2, target_mask))
            amplitudes *= np.where(control_1 & control_2, np.where(target, -1j, 1j), np.where(control_1 & ~control_2 & target, -1, 1))
            basis_indices = np.where(control_1 & control_2, basis_indices ^ target_mask, basis_indices)
        elif name in ("s", "sdg", "p"):
            angle = float(instruction.operation.params[0]) if name == "p" else np.pi / 2 * (1 if name == "s" else -1)
            amplitudes *= np.where((basis_indices & (1 << qubits[0])) != 0, np.exp(1j * angle), 1)
        elif name in ("ry", "ch", "h"):
            target_mask = 1 << qubits[-1]
            if name == "ry":
                active = np.ones(basis_indices.size, dtype=bool)
                half_angle = float(instruction.operation.params[0]) / 2
                m00, m01, m10, m11 = np.cos(half_angle), -np.sin(half_angle), np.sin(half_angle), np.cos(half_angle)
            else:
                # A Hadamard is the controlled one without its control, which is the only difference between the two.
                active = (basis_indices & (1 << qubits[0])) != 0 if name == "ch" else np.ones(basis_indices.size, dtype=bool)
                m00 = m01 = m10 = 1 / np.sqrt(2)
                m11 = -m00
            passive_indices, passive_amplitudes = basis_indices[~active], amplitudes[~active]
            active_indices, active_amplitudes = basis_indices[active], amplitudes[active]
            base = active_indices & ~target_mask
            target_set = (active_indices & target_mask) != 0
            unique_base, positions = np.unique(base, return_inverse=True)
            amplitude_0 = np.zeros(unique_base.size, dtype=complex)
            amplitude_1 = np.zeros(unique_base.size, dtype=complex)
            amplitude_0[positions[~target_set]] = active_amplitudes[~target_set]
            amplitude_1[positions[target_set]] = active_amplitudes[target_set]
            basis_indices = np.concatenate([passive_indices, unique_base, unique_base | target_mask])
            amplitudes = np.concatenate([passive_amplitudes, m00 * amplitude_0 + m01 * amplitude_1, m10 * amplitude_0 + m11 * amplitude_1])
            keep = np.abs(amplitudes) > prune
            basis_indices, amplitudes = basis_indices[keep], amplitudes[keep]
        else:
            raise ValueError(f"unsupported gate {name}")
    return basis_indices, amplitudes


if __name__ == "__main__":
    unittest_main()
