"""Tests sequential colored Motzkin state-preparation circuits."""

from __future__ import annotations

from inspect import signature
from unittest import TestCase, main as unittest_main

import numpy as np
from numpy.typing import NDArray
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from spin_chain_state_prep.preparation import __all__ as preparation_public_api
from spin_chain_state_prep.preparation import ColoredMotzkinPrep, MotzkinAncillaPrep, MotzkinCXPrep, MotzkinDepthPrep, MotzkinQubitPrep, \
    TwoColorPrep, WalkStatePrep, get_motzkin_circuit


class TestStatePreparationHierarchy(TestCase):
    """Checks that optimization-specific preparations share the common template method."""

    def test_module_exposes_only_factories(self):
        """Verifies the preparation module declares only circuit factories as public."""
        self.assertEqual(preparation_public_api, ["get_fredkin_circuit", "get_motzkin_circuit"])

    def test_target_implementations_use_common_preparation_template(self):
        """Verifies target interfaces delegate to the common preparation body."""
        self.assertIn("prepare_template", WalkStatePrep.__dict__)
        self.assertIn("prepare_directions", WalkStatePrep.__abstractmethods__)
        self.assertTrue(issubclass(ColoredMotzkinPrep, TwoColorPrep))
        self.assertNotIn("prepare_template", ColoredMotzkinPrep.__dict__)
        self.assertNotIn("prepare", ColoredMotzkinPrep.__dict__)
        self.assertIn("prepare_color", ColoredMotzkinPrep.__dict__)
        self.assertNotIn("push_color_stack", WalkStatePrep.__dict__)
        self.assertIn("push_color_stack", TwoColorPrep.__dict__)
        for preparation_class in (MotzkinQubitPrep, MotzkinCXPrep, MotzkinDepthPrep):
            with self.subTest(preparation_class=preparation_class):
                self.assertTrue(issubclass(preparation_class, ColoredMotzkinPrep))
                self.assertNotIn("prepare_site", preparation_class.__dict__)
        self.assertIn("prepare", MotzkinQubitPrep.__dict__)
        self.assertIn("prepare", MotzkinAncillaPrep.__dict__)
        self.assertNotIn("prepare", MotzkinCXPrep.__dict__)
        self.assertNotIn("prepare", MotzkinDepthPrep.__dict__)
        self.assertTrue(issubclass(MotzkinCXPrep, MotzkinAncillaPrep))
        self.assertTrue(issubclass(MotzkinDepthPrep, MotzkinAncillaPrep))

    def test_target_interfaces_expose_only_relevant_arguments(self):
        """Verifies each concrete target presents only its supported preparation arguments."""
        self.assertEqual(tuple(signature(MotzkinQubitPrep.prepare).parameters), ("self", "num_sites", "height_cap"))
        for preparation_class in (MotzkinCXPrep, MotzkinDepthPrep):
            with self.subTest(preparation_class=preparation_class):
                self.assertEqual(tuple(signature(preparation_class.prepare).parameters), ("self", "num_sites"))

    def test_template_interfaces_do_not_repeat_derived_context(self):
        """Verifies internal template steps receive completion tables instead of their derivable dimensions."""
        self.assertEqual(tuple(signature(WalkStatePrep.prepare_site).parameters), ("self", "circuit", "counts", "site"))
        for preparation_class in (MotzkinQubitPrep, MotzkinAncillaPrep):
            with self.subTest(preparation_class=preparation_class):
                self.assertEqual(tuple(signature(preparation_class.prepare_directions).parameters)[:4], ("self", "circuit", "counts", "site"))

    def test_target_implementations_are_stateless(self):
        """Verifies preparation instances retain no state before or after building a circuit."""
        for preparation_class in (MotzkinQubitPrep, MotzkinCXPrep, MotzkinDepthPrep):
            with self.subTest(preparation_class=preparation_class):
                preparation = preparation_class()
                self.assertEqual(preparation.__dict__, {})
                preparation.prepare(3)
                self.assertEqual(preparation.__dict__, {})

    def test_factory_selects_target_implementation(self):
        """Verifies each optimization target builds the circuit of its corresponding preparation class."""
        for optimization_target, preparation_class in (("qubits", MotzkinQubitPrep), ("cx", MotzkinCXPrep), ("depth", MotzkinDepthPrep)):
            with self.subTest(optimization_target=optimization_target):
                self.assertEqual(get_motzkin_circuit(3, optimization_target), preparation_class().prepare(3))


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
                expected_ancilla_count = max(1, (chain_length // 2).bit_length())
                self.assertEqual(circuit.num_qubits, 3 * chain_length + expected_ancilla_count)
                assert_exact_colored_motzkin_state(self, circuit, chain_length)

    def test_depth_optimized_circuit_prepares_exact_state(self):
        """Verifies the depth-optimized height-ancilla sequential circuit for small odd and even chain lengths."""
        for chain_length in (1, 3, 4):
            with self.subTest(chain_length=chain_length):
                circuit = get_motzkin_circuit(chain_length, "depth")
                expected_ancilla_count = max(1, (chain_length // 2).bit_length())
                self.assertEqual(circuit.num_qubits, 3 * chain_length + expected_ancilla_count)
                assert_exact_colored_motzkin_state(self, circuit, chain_length)

    def test_explicit_maximum_cap_prepares_exact_state(self):
        """Verifies the no-ancilla circuit with the height cap set to its maximum useful value stays exact."""
        chain_length = 4
        circuit = get_motzkin_circuit(chain_length, "qubits", height_cap=chain_length // 2)
        self.assertEqual(circuit.num_qubits, 3 * chain_length)
        assert_exact_colored_motzkin_state(self, circuit, chain_length)

    def test_resource_info_verifies_transpiled_ancilla_circuit(self):
        """Verifies the shared resource-info path runs statevector validation."""
        chain_length = 3
        circuit = get_motzkin_circuit(chain_length, "cx")
        num_words = ColoredMotzkinPrep.build_completion_counts(chain_length)[chain_length][0]
        resource_info = WalkStatePrep.prepare_walk_state_info(circuit, chain_length, 3 * chain_length, num_words,
                                                              ColoredMotzkinPrep.target_indices(chain_length))
        self.assertEqual(resource_info["num_sites"], chain_length)
        self.assertEqual(resource_info["qubits"], 3 * chain_length + 1)
        self.assertGreater(resource_info["cx"], 0)
        self.assertGreater(resource_info["depth"], 0)
        self.assertAlmostEqual(resource_info["fidelity"], 1, places=10)


class TestSequentialCappedPreparation(TestCase):
    """Checks height-capped sequential state preparation."""

    def test_capped_circuit_fidelity_matches_analytic_value(self):
        """Verifies capped-state fidelity against the exact analytic cap fraction."""
        chain_length = 4
        height_cap = 1
        circuit = get_motzkin_circuit(chain_length, "qubits", height_cap=height_cap)
        motzkin_word_count = ColoredMotzkinPrep.build_completion_counts(chain_length)[chain_length][0]
        target_basis_indices = np.array(ColoredMotzkinPrep.target_indices(chain_length), dtype=int)
        self.assertAlmostEqual(fidelity_against_uniform_target(circuit, motzkin_word_count, target_basis_indices),
                               MotzkinQubitPrep.fidelity_of_cap(chain_length, height_cap), places=10)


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
