"""Checks exact uncolored negative mirror Motzkin and Fredkin preparation against independently enumerated paths."""

from itertools import product
from unittest import TestCase

import numpy as np
from pytest import mark
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from spin_chain_state_prep.limbo.alt_prep import AltFredkinDepthPrep, AltOneColorFredkinDepthPrep
from spin_chain_state_prep.limbo.negative_mirror import OneColorNegativeFredkinMirrorPrep, OneColorNegativeMotzkinMirrorPrep, \
    OneColorNegativeFredkinMirrorSGPrep, OneColorNegativeMotzkinMirrorSGPrep
from spin_chain_state_prep.preparation import WalkStatePrep


class TestNegativeMirrorPreparation(TestCase):
    """Verifies uniform amplitudes, mirror symmetry and inclusion of paths below zero."""

    def test_exact_uniform_motzkin_mirror_state(self):
        """Checks the full Motzkin statevector against all reflected walks, including negative excursions."""
        preparation = OneColorNegativeMotzkinMirrorPrep()
        for num_sites in (2, 4, 6, 8):
            with self.subTest(num_sites=num_sites):
                indices = []
                for steps in product((-1, 0, 1), repeat=num_sites):
                    if all(steps[site] == -steps[-1 - site] for site in range(num_sites // 2)):
                        indices.append(sum(((step > 0) << (2 * site)) | ((step < 0) << (2 * site + 1)) for site, step in enumerate(steps)))
                self.assertEqual(len(indices), 3 ** (num_sites // 2))
                self.assertEqual(sorted(preparation.target_indices(num_sites)), sorted(indices))
                circuit = preparation.prepare(num_sites)
                self.assertEqual(circuit.num_qubits, 2 * num_sites)
                target_state = np.zeros(2 ** circuit.num_qubits, dtype=complex)
                target_state[indices] = 1 / np.sqrt(len(indices))
                np.testing.assert_allclose(Statevector(circuit).data, target_state, atol=1e-12)

    def test_exact_uniform_fredkin_mirror_state(self):
        """Checks the full Fredkin statevector against all reflected walks, including negative excursions."""
        preparation = OneColorNegativeFredkinMirrorPrep()
        for num_sites in (2, 4, 6, 8, 10, 12):
            with self.subTest(num_sites=num_sites):
                indices = []
                for steps in product((-1, 1), repeat=num_sites):
                    if all(steps[site] == -steps[-1 - site] for site in range(num_sites // 2)):
                        indices.append(sum((step > 0) << site for site, step in enumerate(steps)))
                self.assertEqual(len(indices), 2 ** (num_sites // 2))
                self.assertEqual(sorted(preparation.target_indices(num_sites)), sorted(indices))
                circuit = preparation.prepare(num_sites)
                self.assertEqual(circuit.num_qubits, num_sites)
                target_state = np.zeros(2 ** circuit.num_qubits, dtype=complex)
                target_state[indices] = 1 / np.sqrt(len(indices))
                np.testing.assert_allclose(Statevector(circuit).data, target_state, atol=1e-12)

    def test_transpiled_circuit_prepares_exact_state(self):
        """Checks that synthesis to the shared CX basis preserves uniform amplitudes and has no leakage."""
        for preparation in (OneColorNegativeMotzkinMirrorPrep(), OneColorNegativeFredkinMirrorPrep()):
            with self.subTest(preparation=type(preparation).__name__):
                info = WalkStatePrep.prepare_walk_state_info(preparation.prepare(6), preparation.target_indices(6))
                self.assertAlmostEqual(info["fidelity"], 1, places=10)
                self.assertAlmostEqual(info["leak"], 0, places=10)


@mark.parametrize("preparation_class", (OneColorNegativeMotzkinMirrorSGPrep, OneColorNegativeFredkinMirrorSGPrep))
@mark.parametrize("num_sites", (2, 4, 6))
def test_sequential_negative_mirror_prefixes(preparation_class: type[WalkStatePrep], num_sites: int):
    """Checks every prefix against target probabilities, future sites against zero, and final amplitudes against the exact state.
    :param preparation_class: Sequential preparation for either negative symmetric walk family.
    :param num_sites: Even number of sites simulated."""
    preparation = preparation_class()
    qubits_per_site = preparation.layout_class.qubits_per_site
    num_qubits = qubits_per_site * num_sites + preparation.get_num_ancillas(num_sites)
    target = np.zeros(2 ** num_qubits, dtype=complex)
    indices = preparation.target_indices(num_sites)
    target[indices] = 1 / np.sqrt(len(indices))
    target_state = Statevector(target)
    circuit = QuantumCircuit(num_qubits)
    counts = preparation.build_completion_counts(num_sites)
    preparation.initialize_registers(circuit, preparation.layout_class.at(num_sites, 0))
    for site in range(num_sites):
        layout = preparation.layout_class.at(num_sites, site)
        if site < num_sites - 1:
            preparation.prepare_site(circuit, counts, layout)
        else:
            preparation.finalize_registers(circuit, layout)
        state = Statevector(circuit)
        prefix_qubits = list(range(qubits_per_site * (site + 1)))
        np.testing.assert_allclose(state.probabilities(prefix_qubits), target_state.probabilities(prefix_qubits), atol=1e-12, rtol=0)
        if site < num_sites - 1:
            future_qubits = list(range(qubits_per_site * (site + 1), qubits_per_site * num_sites))
            np.testing.assert_allclose(state.probabilities(future_qubits)[0], 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(state.data, target, atol=1e-12, rtol=0)
    assert circuit == preparation.prepare(num_sites)


@mark.parametrize("preparation_class", (OneColorNegativeMotzkinMirrorSGPrep, OneColorNegativeFredkinMirrorSGPrep))
def test_transpiled_sequential_negative_mirror_state(preparation_class: type[WalkStatePrep]):
    """Checks exactness after synthesis of the sequential circuit into the plotted CX basis.
    :param preparation_class: Sequential preparation for either negative symmetric walk family."""
    preparation = preparation_class()
    info = WalkStatePrep.prepare_walk_state_info(preparation.prepare(6), preparation.target_indices(6))
    np.testing.assert_allclose(info["fidelity"], 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(info["leak"], 0, atol=1e-12, rtol=0)


@mark.parametrize("preparation_class", (AltOneColorFredkinDepthPrep, AltFredkinDepthPrep))
@mark.parametrize("num_sites", (2, 4, 6))
def test_unconfined_fredkin_zero_height(preparation_class: type[WalkStatePrep], num_sites: int):
    """Checks that half-height parity and empty counters leave unconfined Fredkin targets exact with clean ancillas.
    :param preparation_class: Uncolored or 2-colored unconfined Fredkin preparation.
    :param num_sites: Even number of sites simulated."""
    preparation = preparation_class()
    circuit = preparation.prepare(num_sites)
    target = np.zeros(2 ** circuit.num_qubits, dtype=complex)
    indices = preparation.target_indices(num_sites)
    target[indices] = 1 / np.sqrt(len(indices))
    np.testing.assert_allclose(Statevector(circuit).data, target, atol=1e-12, rtol=0)
