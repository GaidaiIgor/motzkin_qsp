"""Tests exact colored Fredkin state preparation."""

from __future__ import annotations

from inspect import signature
from unittest import TestCase, main as unittest_main

import numpy as np
from qiskit.quantum_info import Statevector

from spin_chain_state_prep.preparation import ColoredFredkinPrep, ColoredMotzkinPrep, TwoColorPrep, WalkStatePrep, get_fredkin_circuit


class TestFredkinStatePreparation(TestCase):
    """Checks Fredkin target enumeration and exact circuit preparation."""

    def test_fredkin_and_motzkin_share_walk_template(self):
        """Verifies both state families inherit the common preparation flow."""
        self.assertTrue(issubclass(ColoredFredkinPrep, WalkStatePrep))
        self.assertTrue(issubclass(ColoredFredkinPrep, TwoColorPrep))
        self.assertTrue(issubclass(ColoredMotzkinPrep, WalkStatePrep))
        self.assertNotIn("prepare_template", ColoredFredkinPrep.__dict__)
        self.assertNotIn("prepare_template", ColoredMotzkinPrep.__dict__)
        self.assertNotIn("prepare_site", ColoredFredkinPrep.__dict__)
        self.assertNotIn("prepare_site", ColoredMotzkinPrep.__dict__)
        self.assertIn("prepare_color", ColoredFredkinPrep.__dict__)

    def test_fredkin_preparation_is_stateless(self):
        """Verifies Fredkin preparation retains no state before or after building a circuit."""
        preparation = ColoredFredkinPrep()
        self.assertEqual(preparation.__dict__, {})
        preparation.prepare(4)
        self.assertEqual(preparation.__dict__, {})

    def test_fredkin_steps_do_not_repeat_derived_context(self):
        """Verifies Fredkin count and direction steps accept only independently needed inputs."""
        self.assertEqual(tuple(signature(ColoredFredkinPrep.build_completion_counts).parameters), ("num_sites",))
        self.assertEqual(tuple(signature(ColoredFredkinPrep.prepare_directions).parameters), ("self", "circuit", "counts", "site"))

    def test_target_count_matches_completion_count(self):
        """Verifies target enumeration agrees with the colored Dyck completion count."""
        for num_sites in (2, 4, 6):
            with self.subTest(num_sites=num_sites):
                self.assertEqual(len(ColoredFredkinPrep.target_indices(num_sites)),
                                 ColoredFredkinPrep.build_completion_counts(num_sites)[num_sites][0])

    def test_circuit_prepares_exact_state(self):
        """Verifies small Fredkin circuits prepare uniform positive target amplitudes with clean ancillas."""
        for num_sites in (2, 4, 6):
            with self.subTest(num_sites=num_sites):
                circuit = get_fredkin_circuit(num_sites)
                indices = np.array(ColoredFredkinPrep.target_indices(num_sites), dtype=int)
                target = np.zeros(2 ** circuit.num_qubits)
                target[indices] = 1 / np.sqrt(len(indices))
                self.assertAlmostEqual(abs(np.conj(Statevector(circuit).data) @ target) ** 2, 1, places=10)


if __name__ == "__main__":
    unittest_main()
