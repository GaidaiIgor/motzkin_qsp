"""Tests sequential colored Motzkin state-preparation circuits."""

from collections.abc import Callable
from pathlib import Path
import sys
from typing import Self
from unittest import TestCase, main as unittest_main

import numpy as np
from numpy.typing import NDArray
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src_principled_1"))

from colored_motzkin_approx import colored_motzkin_circuit as colored_motzkin_circuit_capped
from colored_motzkin_approx import fidelity_of_cap as capped_fidelity
from colored_motzkin_approx import make_D as make_capped_reference_counts
from colored_motzkin_approx import target_indices as capped_target_indices
from colored_motzkin_prep import colored_motzkin_circuit as colored_motzkin_circuit_ancilla_free
from colored_motzkin_prep import make_D as make_ancilla_free_counts
from colored_motzkin_prep import target_indices as ancilla_free_target_indices
from colored_motzkin_prep_ancilla import colored_motzkin_circuit_ancilla
from colored_motzkin_prep_ancilla import make_D as make_ancilla_counts
from colored_motzkin_prep_ancilla import prepare_motzkin_state_info
from colored_motzkin_prep_ancilla import target_indices as ancilla_target_indices
from motzkin_linear_mux import colored_motzkin_circuit_linmux

CountBuilder = Callable[[int], list[list[int]]]
TargetIndexBuilder = Callable[[int], list[int]]


class TestSequentialTargetEnumeration(TestCase):
    """Checks target-basis enumeration used by sequential circuit verification."""

    def test_target_index_count_matches_suffix_count(self: Self):
        """Verifies target index enumeration counts equal colored Motzkin suffix counts."""
        for chain_length in range(1, 6):
            with self.subTest(chain_length=chain_length):
                motzkin_word_count = make_ancilla_counts(chain_length)[chain_length][0]
                self.assertEqual(len(ancilla_target_indices(chain_length)), motzkin_word_count)
                self.assertEqual(set(ancilla_target_indices(chain_length)), set(ancilla_free_target_indices(chain_length)))


class TestSequentialExactPreparation(TestCase):
    """Checks exact sequential state-preparation circuits against uniform colored Motzkin targets."""

    def test_ancilla_free_circuit_prepares_exact_state(self: Self):
        """Verifies the original ancilla-free sequential circuit for small even chain lengths."""
        for chain_length in (2, 4):
            with self.subTest(chain_length=chain_length):
                circuit = colored_motzkin_circuit_ancilla_free(chain_length)
                self.assertEqual(circuit.num_qubits, 3 * chain_length)
                assert_exact_colored_motzkin_state(self, circuit, chain_length, make_ancilla_free_counts, ancilla_free_target_indices)

    def test_ancilla_circuit_prepares_exact_state(self: Self):
        """Verifies the explicit-height-ancilla sequential circuit for small odd and even chain lengths."""
        for chain_length in (1, 3, 4):
            with self.subTest(chain_length=chain_length):
                circuit = colored_motzkin_circuit_ancilla(chain_length)
                expected_ancilla_count = max(1, (chain_length // 2).bit_length())
                self.assertEqual(circuit.num_qubits, 3 * chain_length + expected_ancilla_count)
                assert_exact_colored_motzkin_state(self, circuit, chain_length, make_ancilla_counts, ancilla_target_indices)

    def test_linear_mux_circuit_prepares_exact_state(self: Self):
        """Verifies the linear-multiplexor sequential circuit for small odd and even chain lengths."""
        for chain_length in (1, 3, 4):
            with self.subTest(chain_length=chain_length):
                circuit = colored_motzkin_circuit_linmux(chain_length, L=None)
                self.assertEqual(circuit.num_qubits, 3 * chain_length)
                assert_exact_colored_motzkin_state(self, circuit, chain_length, make_ancilla_free_counts, ancilla_free_target_indices)

    def test_capped_circuit_exact_mode_prepares_exact_state(self: Self):
        """Verifies the capped sequential circuit in exact mode."""
        chain_length = 4
        circuit = colored_motzkin_circuit_capped(chain_length, L=None)
        self.assertEqual(circuit.num_qubits, 3 * chain_length)
        assert_exact_colored_motzkin_state(self, circuit, chain_length, make_capped_reference_counts, capped_target_indices)

    def test_resource_info_verifies_transpiled_ancilla_circuit(self: Self):
        """Verifies the shared resource-info path runs statevector validation."""
        chain_length = 3
        resource_info = prepare_motzkin_state_info(chain_length, verify=True)
        self.assertEqual(resource_info["N"], chain_length)
        self.assertEqual(resource_info["qubits"], 3 * chain_length + 1)
        self.assertGreater(resource_info["cx"], 0)
        self.assertGreater(resource_info["depth"], 0)
        self.assertAlmostEqual(resource_info["fid"], 1, places=10)


class TestSequentialCappedPreparation(TestCase):
    """Checks height-capped sequential state preparation."""

    def test_capped_circuit_fidelity_matches_analytic_value(self: Self):
        """Verifies capped-state fidelity against the exact analytic cap fraction."""
        chain_length = 4
        height_cap = 1
        circuit = colored_motzkin_circuit_capped(chain_length, L=height_cap)
        motzkin_word_count = make_capped_reference_counts(chain_length)[chain_length][0]
        target_basis_indices = np.array(capped_target_indices(chain_length), dtype=int)
        self.assertAlmostEqual(fidelity_against_uniform_target(circuit, motzkin_word_count, target_basis_indices),
                               capped_fidelity(chain_length, height_cap), places=10)


def assert_exact_colored_motzkin_state(test_case: TestCase, circuit: QuantumCircuit, chain_length: int, make_counts: CountBuilder,
                                       build_target_indices: TargetIndexBuilder):
    """Asserts that a circuit prepares the exact uniform colored Motzkin state.
    :param test_case: Test case that receives the assertion.
    :param circuit: Circuit to simulate.
    :param chain_length: Number of spin-2 sites in the Motzkin chain.
    :param make_counts: Function returning colored Motzkin suffix-count table.
    :param build_target_indices: Function returning target computational-basis indices."""
    motzkin_word_count = make_counts(chain_length)[chain_length][0]
    target_basis_indices = np.array(build_target_indices(chain_length), dtype=int)
    test_case.assertEqual(len(target_basis_indices), motzkin_word_count)
    test_case.assertAlmostEqual(fidelity_against_uniform_target(circuit, motzkin_word_count, target_basis_indices), 1, places=10)


def fidelity_against_uniform_target(circuit: QuantumCircuit, motzkin_word_count: int, target_basis_indices: NDArray) -> float:
    """Computes fidelity against the uniform state over target basis indices.
    :param circuit: Circuit to simulate.
    :param motzkin_word_count: Number of target colored Motzkin words.
    :param target_basis_indices: Computational-basis indices with nonzero target amplitude.
    :return: Fidelity against the uniform target state."""
    target_state = np.zeros(2 ** circuit.num_qubits, dtype=float)
    target_state[target_basis_indices] = 1 / np.sqrt(motzkin_word_count)
    state = Statevector(circuit).data
    return float(abs(np.conj(state) @ target_state) ** 2)


if __name__ == "__main__":
    unittest_main()
