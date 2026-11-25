"""Tests sequential colored Motzkin state-preparation circuits."""

from __future__ import annotations

from unittest import TestCase, main as unittest_main
from unittest.mock import patch

import numpy as np
from numpy.typing import NDArray
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from spin_chain_state_prep.preparation import ColoredMotzkinPrep, Layout, MotzkinCXPrep, MotzkinDepthPrep, MotzkinQubitLayout, \
    MotzkinQubitPrep, WalkStatePrep, get_motzkin_circuit


class TestSequentialTargetEnumeration(TestCase):
    """Checks target-basis enumeration used by sequential circuit verification."""

    def test_target_index_count_matches_suffix_count(self):
        """Verifies target index enumeration counts equal colored Motzkin suffix counts."""
        for chain_length in range(1, 6):
            with self.subTest(chain_length=chain_length):
                motzkin_word_count = ColoredMotzkinPrep.build_completion_counts(chain_length)[chain_length][0]
                self.assertEqual(len(ColoredMotzkinPrep.target_indices(chain_length)), motzkin_word_count)


class TestSequentialExactPreparation(TestCase):
    """Checks exact sequential state-preparation circuits against uniform colored Motzkin targets."""

    def test_factory_selects_target_implementation(self):
        """Verifies each optimization target builds the circuit of its corresponding preparation class."""
        for optimization_target, preparation_class in (("qubits", MotzkinQubitPrep), ("cx", MotzkinCXPrep), ("depth", MotzkinDepthPrep)):
            with self.subTest(optimization_target=optimization_target):
                self.assertEqual(get_motzkin_circuit(3, optimization_target), preparation_class().prepare(3))

    def test_no_ancilla_circuit_prepares_exact_state(self):
        """Verifies the no-ancilla sequential circuit for small odd and even chain lengths."""
        for chain_length in (1, 2, 3, 4):
            with self.subTest(chain_length=chain_length):
                circuit = get_motzkin_circuit(chain_length, "qubits")
                self.assertEqual(circuit.num_qubits, 3 * chain_length)
                assert_exact_colored_motzkin_state(self, circuit, chain_length)

    def test_ancilla_circuit_prepares_exact_state(self):
        """Verifies the explicit-height-ancilla sequential circuit for small odd and even chain lengths."""
        for chain_length in (1, 3, 4):
            with self.subTest(chain_length=chain_length):
                circuit = get_motzkin_circuit(chain_length, "cx")
                expected_ancilla_count = (chain_length // 2).bit_length()
                self.assertEqual(circuit.num_qubits, 3 * chain_length + expected_ancilla_count)
                assert_exact_colored_motzkin_state(self, circuit, chain_length)

    def test_depth_optimized_circuit_prepares_exact_state(self):
        """Verifies the depth-optimized height-ancilla sequential circuit for small odd and even chain lengths."""
        for chain_length in (1, 3, 4):
            with self.subTest(chain_length=chain_length):
                circuit = get_motzkin_circuit(chain_length, "depth")
                expected_ancilla_count = (chain_length // 2).bit_length()
                self.assertEqual(circuit.num_qubits, 3 * chain_length + expected_ancilla_count)
                assert_exact_colored_motzkin_state(self, circuit, chain_length)

    def test_resource_info_verifies_transpiled_ancilla_circuit(self):
        """Verifies the shared resource-info path runs statevector validation."""
        chain_length = 3
        circuit = get_motzkin_circuit(chain_length, "cx")
        resource_info = WalkStatePrep.prepare_walk_state_info(circuit, ColoredMotzkinPrep.target_indices(chain_length))
        self.assertEqual(resource_info["qubits"], 3 * chain_length + 1)
        self.assertGreater(resource_info["cx"], 0)
        self.assertGreater(resource_info["depth"], 0)
        self.assertAlmostEqual(resource_info["fidelity"], 1, places=10)


class TestBorrowedHeightCounter(TestCase):
    """Checks the binary height counter that the no-ancilla target borrows from its own data qubits."""

    def test_every_borrowable_counter_phase_prepares_exact_state(self):
        """Verifies exactness for each counter phase the free band allows, not just the one the band itself ends at.
        Only the shortest chains have a statevector small enough to simulate, so the counter, its relocation and its
        teardown are exercised here by forcing every phase length the band can hold, and with it every height the
        teardown can be left to clear."""
        for chain_length in range(2, 8):
            for last_height_site in range(-1, count_borrowable_counter_sites(chain_length)):
                with self.subTest(chain_length=chain_length, last_height_site=last_height_site):
                    with patch.object(MotzkinQubitLayout, "get_height_and_carry_qubits", borrowing_until(MotzkinQubitLayout, last_height_site)):
                        assert_exact_colored_motzkin_state(self, MotzkinQubitPrep().prepare(chain_length), chain_length)

    def test_counter_never_touches_occupied_qubits(self):
        """Verifies the borrowed qubits stay clear of the prepared sites at the lengths past statevector simulation.
        An overlap there would silently corrupt the state rather than raise, so each site's gates are checked against
        the qubits already spoken for."""
        for chain_length in range(7, 25):
            with self.subTest(chain_length=chain_length):
                counts = ColoredMotzkinPrep.build_completion_counts(chain_length)
                preparation = MotzkinQubitPrep()
                circuit = QuantumCircuit(3 * chain_length)
                preparation.initialize_registers(circuit, MotzkinQubitLayout.at(chain_length, 0))
                for prepared_sites in range(chain_length - 1):
                    gate_count = len(circuit.data)
                    preparation.prepare_site(circuit, counts, MotzkinQubitLayout.at(chain_length, prepared_sites))
                    stack_qubits = range(3 * chain_length - 1 - min(prepared_sites + 1, chain_length - prepared_sites), 3 * chain_length)
                    touched = {circuit.find_bit(qubit).index for instruction in circuit.data[gate_count:] for qubit in instruction.qubits}
                    borrowed = touched - set(range(3 * prepared_sites, 3 * prepared_sites + 3)) - set(stack_qubits)
                    self.assertEqual(borrowed & set(range(3 * prepared_sites)), set(), f"prepared_sites {prepared_sites} borrows an already prepared qubit")


def count_borrowable_counter_sites(chain_length: int) -> int:
    """Counts the leading sites whose free qubits can hold the borrowed counter.
    :param chain_length: Number of spin-2 sites in the Motzkin chain.
    :return: Number of sites that can hold the counter."""
    return sum(1 for prepared_sites in range(chain_length) if MotzkinQubitLayout.at(chain_length, prepared_sites).height_qubits)


def borrowing_until(layout_class: type[Layout], last_height_site: int) -> classmethod:
    """Builds a layout hook that borrows the counter up to the given site and nothing past it.
    :param layout_class: Layout class whose borrowing is being cut short.
    :param last_height_site: Index of the last site that should borrow the counter.
    :return: Replacement for the layout's get_height_and_carry_qubits."""
    borrow = layout_class.get_height_and_carry_qubits.__func__

    def phase(cls, num_sites, prepared_sites, height_size, carry_size, free_qubits):
        """Borrows as the layout would while the site is within the forced phase, and nothing once it is past it."""
        if prepared_sites > last_height_site:
            return [], []
        return borrow(cls, num_sites, prepared_sites, height_size, carry_size, free_qubits)

    return classmethod(phase)


def assert_exact_colored_motzkin_state(test_case: TestCase, circuit: QuantumCircuit, chain_length: int):
    """Asserts that a circuit prepares the exact uniform colored Motzkin state.
    :param test_case: Test case that receives the assertion.
    :param circuit: Circuit to simulate.
    :param chain_length: Number of spin-2 sites in the Motzkin chain."""
    motzkin_word_count = ColoredMotzkinPrep.build_completion_counts(chain_length)[chain_length][0]
    target_basis_indices = np.array(ColoredMotzkinPrep.target_indices(chain_length), dtype=int)
    test_case.assertEqual(len(target_basis_indices), motzkin_word_count)
    test_case.assertAlmostEqual(fidelity_against_uniform_target(circuit, motzkin_word_count, target_basis_indices), 1, places=10)


def fidelity_against_uniform_target(circuit: QuantumCircuit, motzkin_word_count: int, target_basis_indices: NDArray[int]) -> float:
    """Computes fidelity against the uniform state over target basis indices.
    :param circuit: Circuit to simulate.
    :param motzkin_word_count: Number of target colored Motzkin words.
    :param target_basis_indices: Computational-basis indices with nonzero target amplitude.
    :return: Fidelity against the uniform target state."""
    target_state = np.zeros(2 ** circuit.num_qubits, dtype=float)
    target_state[target_basis_indices] = 1 / np.sqrt(motzkin_word_count)
    state = Statevector(circuit).data
    return abs(np.conj(state) @ target_state) ** 2


if __name__ == "__main__":
    unittest_main()
