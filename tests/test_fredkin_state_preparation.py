"""Tests exact colored Fredkin state preparation across optimization targets."""

from __future__ import annotations

from inspect import signature
from unittest import TestCase, main as unittest_main

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from spin_chain_state_prep.preparation import ColoredFredkinPrep, ColoredMotzkinPrep, FredkinAncillaPrep, FredkinQubitPrep, TwoColorPrep, \
    WalkStatePrep, get_fredkin_circuit
from test_ancilla_circuit_primitives import sparse_simulate


class TestFredkinStatePreparationHierarchy(TestCase):
    """Checks that Fredkin targets share the common walk template with Motzkin."""

    def test_fredkin_and_motzkin_share_walk_template(self):
        """Verifies both state families inherit the common preparation flow through parallel hierarchies."""
        self.assertTrue(issubclass(ColoredFredkinPrep, WalkStatePrep))
        self.assertTrue(issubclass(ColoredFredkinPrep, TwoColorPrep))
        self.assertTrue(issubclass(ColoredMotzkinPrep, WalkStatePrep))
        self.assertNotIn("prepare_template", ColoredFredkinPrep.__dict__)
        self.assertNotIn("prepare_site", ColoredFredkinPrep.__dict__)
        self.assertIn("prepare_color", ColoredFredkinPrep.__dict__)
        for preparation_class in (FredkinQubitPrep, FredkinAncillaPrep):
            with self.subTest(preparation_class=preparation_class):
                self.assertTrue(issubclass(preparation_class, ColoredFredkinPrep))
                self.assertNotIn("prepare_site", preparation_class.__dict__)
                self.assertIn("prepare", preparation_class.__dict__)

    def test_target_implementations_are_stateless(self):
        """Verifies preparation instances retain no state before or after building a circuit."""
        for preparation_class in (FredkinQubitPrep, FredkinAncillaPrep):
            with self.subTest(preparation_class=preparation_class):
                preparation = preparation_class()
                self.assertEqual(preparation.__dict__, {})
                preparation.prepare(4)
                self.assertEqual(preparation.__dict__, {})

    def test_factory_maps_targets_with_cx_and_depth_coinciding(self):
        """Verifies the factory maps qubits to its own class and resolves cx and depth to the shared ancilla class."""
        self.assertEqual(get_fredkin_circuit(4, "qubits"), FredkinQubitPrep().prepare(4))
        for optimization_target in ("cx", "depth"):
            with self.subTest(optimization_target=optimization_target):
                self.assertEqual(get_fredkin_circuit(4, optimization_target), FredkinAncillaPrep().prepare(4))
        self.assertEqual(get_fredkin_circuit(6, "cx"), get_fredkin_circuit(6, "depth"))

    def test_steps_do_not_repeat_derived_context(self):
        """Verifies Fredkin count and direction steps accept only independently needed inputs."""
        self.assertEqual(tuple(signature(ColoredFredkinPrep.build_completion_counts).parameters), ("num_sites",))
        self.assertEqual(tuple(signature(FredkinAncillaPrep.prepare_directions).parameters), ("self", "circuit", "counts", "site"))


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
        """Verifies the CX- and depth-optimized circuits use a height counter and prepare the exact state."""
        for optimization_target in ("cx", "depth"):
            for num_sites in (2, 4, 6):
                with self.subTest(optimization_target=optimization_target, num_sites=num_sites):
                    circuit = get_fredkin_circuit(num_sites, optimization_target)
                    self.assertEqual(circuit.num_qubits, 2 * num_sites + max(1, (num_sites // 2).bit_length()))
                    assert_exact_colored_fredkin_state(self, circuit, num_sites)


class TestFredkinExactPreparationBeyondDenseRange(TestCase):
    """Checks the Fredkin targets on chain lengths too wide for dense statevector simulation."""

    def test_exact_uniform_support(self):
        """Verifies exact support and uniform positive amplitudes via sparse simulation for num_sites = 8, 10."""
        for optimization_target in ("qubits", "cx", "depth"):
            for num_sites in (8, 10):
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
