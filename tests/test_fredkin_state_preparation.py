"""Tests exact colored Fredkin state preparation across optimization targets."""

from __future__ import annotations

from unittest import TestCase, main as unittest_main
from unittest.mock import patch

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from spin_chain_state_prep.preparation import ColoredFredkinPrep, FredkinAncillaPrep, FredkinQubitLayout, FredkinQubitPrep, get_fredkin_circuit
from test_ancilla_circuit_primitives import sparse_simulate
from test_sequential_state_preparation import borrowing_until


class TestFredkinTargetDispatch(TestCase):
    """Checks that each Fredkin optimization target builds the circuit it names."""

    def test_factory_maps_targets_with_cx_and_depth_coinciding(self):
        """Verifies the factory maps qubits to its own class and resolves cx and depth to the shared ancilla class."""
        self.assertEqual(get_fredkin_circuit(4, "qubits"), FredkinQubitPrep().prepare(4))
        for optimization_target in ("cx", "depth"):
            with self.subTest(optimization_target=optimization_target):
                self.assertEqual(get_fredkin_circuit(4, optimization_target), FredkinAncillaPrep().prepare(4))
        self.assertEqual(get_fredkin_circuit(6, "cx"), get_fredkin_circuit(6, "depth"))


class TestFredkinTargetEnumeration(TestCase):
    """Checks Fredkin target-basis enumeration used by circuit verification."""

    def test_target_count_matches_completion_count(self):
        """Verifies target enumeration agrees with the colored Dyck completion count."""
        for num_sites in (2, 4, 6, 8):
            with self.subTest(num_sites=num_sites):
                self.assertEqual(len(ColoredFredkinPrep.target_indices(num_sites)),
                                 ColoredFredkinPrep.build_completion_counts(num_sites)[num_sites][0])


class TestFredkinExactPreparation(TestCase):
    """Checks exact Fredkin preparation for every optimization target."""

    def test_qubit_circuit_prepares_exact_state(self):
        """Verifies the no-ancilla circuit uses exactly two qubits per site and prepares the exact state."""
        for num_sites in (2, 4, 6):
            with self.subTest(num_sites=num_sites):
                circuit = get_fredkin_circuit(num_sites, "qubits")
                self.assertEqual(circuit.num_qubits, 2 * num_sites)
                assert_exact_colored_fredkin_state(self, circuit, num_sites)

    def test_ancilla_circuits_prepare_exact_state(self):
        """Verifies the CX- and depth-optimized circuits use a height counter and prepare the exact state.
        The counter holds half the reachable height, the other half being the parity a Dyck site steps into, so the
        register is the bit-length of a quarter of the chain rather than of half of it."""
        for optimization_target in ("cx", "depth"):
            for num_sites in (2, 4, 6):
                with self.subTest(optimization_target=optimization_target, num_sites=num_sites):
                    circuit = get_fredkin_circuit(num_sites, optimization_target)
                    self.assertEqual(circuit.num_qubits, 2 * num_sites + (num_sites // 4).bit_length())
                    assert_exact_colored_fredkin_state(self, circuit, num_sites)


class TestFredkinBorrowedHeightCounter(TestCase):
    """Checks the binary height counter that the no-ancilla Fredkin target borrows from its own data qubits."""

    def test_every_borrowable_counter_phase_prepares_exact_state(self):
        """Verifies exactness for each counter phase the free band allows, not just the one the band itself ends at.
        Only the shortest chains have a statevector small enough to simulate, so the counter, its relocation and its
        teardown are exercised here by forcing every phase length the band can hold, and with it every height the
        teardown can be left to clear."""
        for num_sites in (4, 6, 8):
            for last_height_site in range(-1, num_sites - 1):
                with self.subTest(num_sites=num_sites, last_height_site=last_height_site):
                    with patch.object(FredkinQubitLayout, "get_height_and_carry_qubits",
                                      borrowing_until(FredkinQubitLayout, last_height_site)):
                        assert_exact_colored_fredkin_state(self, FredkinQubitPrep().prepare(num_sites), num_sites)

    def test_counter_never_touches_occupied_qubits(self):
        """Verifies the borrowed qubits stay clear of the prepared sites at the lengths that turn the counter on.
        Those lengths are past statevector simulation, and an overlap there would silently corrupt the state rather than
        raise, so each site's gates are checked against the qubits already spoken for."""
        for num_sites in range(12, 25, 2):
            with self.subTest(num_sites=num_sites):
                counts = ColoredFredkinPrep.build_completion_counts(num_sites)
                preparation = FredkinQubitPrep()
                circuit = QuantumCircuit(2 * num_sites)
                preparation.initialize_registers(circuit, FredkinQubitLayout.at(num_sites, 0))
                for prepared_sites in range(num_sites - 1):
                    gate_count = len(circuit.data)
                    layout = FredkinQubitLayout.at(num_sites, prepared_sites)
                    preparation.prepare_site(circuit, counts, layout)
                    touched = {circuit.find_bit(qubit).index for instruction in circuit.data[gate_count:] for qubit in instruction.qubits}
                    borrowed = touched - set(layout.site_qubits) - set(layout.stack_qubits)
                    self.assertEqual(borrowed & set(range(2 * prepared_sites)), set(), f"prepared_sites {prepared_sites} borrows a prepared qubit")


class TestFredkinExactPreparationBeyondDenseRange(TestCase):
    """Checks the Fredkin targets on chain lengths too wide for dense statevector simulation."""

    def test_exact_uniform_support(self):
        """Verifies exact support and uniform positive amplitudes via sparse simulation, over the cutoff that turns the
        borrowed counter on at twelve sites."""
        for optimization_target in ("qubits", "cx", "depth"):
            for num_sites in (8, 10, 12):
                with self.subTest(optimization_target=optimization_target, num_sites=num_sites):
                    basis_indices, amplitudes = sparse_simulate(get_fredkin_circuit(num_sites, optimization_target))
                    order = np.argsort(basis_indices)
                    basis_indices, amplitudes = basis_indices[order], amplitudes[order]
                    expected_indices = np.array(sorted(ColoredFredkinPrep.target_indices(num_sites)), dtype=int)
                    self.assertTrue(np.array_equal(basis_indices, expected_indices))
                    num_words = ColoredFredkinPrep.build_completion_counts(num_sites)[num_sites][0]
                    self.assertLess(np.max(np.abs(amplitudes - 1 / np.sqrt(num_words))), 1e-10)


def assert_exact_colored_fredkin_state(test_case: TestCase, circuit: QuantumCircuit, num_sites: int):
    """Asserts that a circuit prepares the exact uniform colored Fredkin state.
    :param test_case: Test case that receives the assertion.
    :param circuit: Circuit to simulate.
    :param num_sites: Number of sites in the Fredkin chain."""
    num_words = ColoredFredkinPrep.build_completion_counts(num_sites)[num_sites][0]
    indices = np.array(ColoredFredkinPrep.target_indices(num_sites), dtype=int)
    test_case.assertEqual(len(indices), num_words)
    target = np.zeros(2 ** circuit.num_qubits)
    target[indices] = 1 / np.sqrt(num_words)
    test_case.assertAlmostEqual(abs(np.conj(Statevector(circuit).data) @ target) ** 2, 1, places=10)


if __name__ == "__main__":
    unittest_main()
