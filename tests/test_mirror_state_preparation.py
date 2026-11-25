"""Checks exact amplified and sequential mirror preparation, phase oracles and asymptotic circuit growth."""
from itertools import accumulate, product
from math import comb

import numpy as np
from pytest import mark
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector

from spin_chain_state_prep.common import apply_uniformly_controlled_ry_prefix
from spin_chain_state_prep.limbo.alt_prep import OneColorFredkinDepthPrep, OneColorMotzkinDepthPrep
from spin_chain_state_prep.limbo.mirror import MirrorPrep, OneColorFredkinMirrorPrep, OneColorMotzkinMirrorPrep, ReverseMirrorPrep, \
    OneColorFredkinMirrorReversePrep, OneColorMotzkinMirrorReversePrep, OneColorMotzkinMirrorReverseDepthPrep, get_mirror_prep
from test_ancilla_circuit_primitives import sparse_simulate


@mark.parametrize("family,num_sites", [(family, sites) for family in ("motzkin", "fredkin") for sites in (2, 4, 6)] + [("fredkin", 8)])
@mark.parametrize("sequential", (False, True))
def test_exact_mirror_state(family: str, num_sites: int, sequential: bool):
    """Checks every amplitude against independently enumerated walks, including zeros on all ancillary states.
    :param family: Motzkin or Fredkin site alphabet.
    :param num_sites: Even chain length simulated.
    :param sequential: Whether to exercise the retained site-by-site implementation."""
    preparation = get_mirror_prep(family, sequential)
    circuit = preparation.prepare(num_sites)
    target = np.zeros(2 ** circuit.num_qubits, dtype=complex)
    indices = []
    for steps in product((-1, 0, 1) if family == "motzkin" else (-1, 1), repeat=num_sites // 2):
        if min(accumulate(steps)) < 0:
            continue
        word = [*steps, *(-step for step in reversed(steps))]
        indices.append(sum(((step > 0) << (2 * site)) | ((step < 0) << (2 * site + 1)) for site, step in enumerate(word))
                       if family == "motzkin" else sum((step > 0) << site for site, step in enumerate(word)))
    assert sorted(preparation.target_indices(num_sites)) == sorted(indices)
    target[indices] = 1 / np.sqrt(len(indices))
    np.testing.assert_allclose(Statevector(circuit).data, target, atol=1e-12, rtol=0)


@mark.parametrize("preparation_class", (OneColorMotzkinMirrorPrep, OneColorFredkinMirrorPrep))
def test_prefix_counts_and_amplification_probability(preparation_class: type[MirrorPrep]):
    """Checks exact meander counts independently and verifies that every tested recursion needs only one iteration.
    :param preparation_class: Amplified preparation for one of the two alphabets."""
    for length in range(129):
        expected = sum(comb(length, steps) * comb(steps, steps // 2) for steps in range(length + 1)) \
            if preparation_class.has_flat_step else comb(length, length // 2)
        assert preparation_class.count_prefixes(length) == expected
        denominator = (3 if preparation_class.has_flat_step else 2) ** (length - length // 4) * preparation_class.count_prefixes(length // 4)
        assert 4 * expected >= denominator


@mark.parametrize("preparation_class", (OneColorMotzkinMirrorPrep, OneColorFredkinMirrorPrep))
@mark.parametrize("num_sites", (2, 3, 4))
def test_nonnegative_phase_oracle(preparation_class: type[MirrorPrep], num_sites: int):
    """Checks both dilution values and every walk, including paths that cross below zero and later recover.
    :param preparation_class: Family-specific signed-counter oracle.
    :param num_sites: Number of free-ending steps inspected."""
    preparation = preparation_class()
    data_width = preparation.layout_class.qubits_per_site * num_sites
    width = num_sites.bit_length() + preparation.has_flat_step
    coin = data_width + num_sites + width + max(2, width - 1)
    circuit = QuantumCircuit(coin + 1)
    target = np.zeros(2 ** circuit.num_qubits, dtype=complex)
    for steps in product((-1, 0, 1) if preparation.has_flat_step else (-1, 1), repeat=num_sites):
        index = sum(((step > 0) << (2 * site)) | ((step < 0) << (2 * site + 1)) for site, step in enumerate(steps)) \
            if preparation.has_flat_step else sum((step > 0) << site for site, step in enumerate(steps))
        target[index] = 1
        target[index | (1 << coin)] = -1 if min(accumulate(steps)) >= 0 else 1
    target /= np.linalg.norm(target)
    state = Statevector(np.abs(target))
    preparation.mark_prefixes(circuit, num_sites, list(range(data_width, coin)), coin)
    np.testing.assert_allclose(state.evolve(circuit).data, target, atol=1e-12, rtol=0)


@mark.parametrize("family", ("motzkin", "fredkin"))
def test_transpiled_mirror_state(family: str):
    """Checks exact amplitudes after synthesis into the same native basis used for resource reporting.
    :param family: Walk family whose amplified circuit is transpiled."""
    preparation = get_mirror_prep(family)
    circuit = transpile(preparation.prepare(4), basis_gates=["cx", "rz", "sx", "x"], optimization_level=3, seed_transpiler=7)
    target = np.zeros(2 ** circuit.num_qubits, dtype=complex)
    indices = preparation.target_indices(4)
    target[indices] = 1 / np.sqrt(len(indices))
    np.testing.assert_allclose(Statevector(circuit).data, target, atol=1e-12, rtol=0)


@mark.parametrize("family", ("motzkin", "fredkin"))
def test_nested_amplification(family: str):
    """Checks two active amplification levels, including descendant dilution qubits in the inverse reflection.
    :param family: Walk family whose sixteen-site state is simulated sparsely."""
    preparation = OneColorMotzkinMirrorPrep() if family == "motzkin" else OneColorFredkinMirrorPrep()
    circuit = preparation.prepare(16).decompose(gates_to_decompose="cry_o0").decompose(gates_to_decompose="cry")
    indices, amplitudes = sparse_simulate(circuit)
    assert sorted(indices) == sorted(preparation.target_indices(16))
    np.testing.assert_allclose(amplitudes * np.exp(1j * circuit.global_phase), 1 / np.sqrt(len(indices)), atol=1e-12, rtol=0)


@mark.parametrize("family", ("motzkin", "fredkin"))
def test_sequential_mirror_prefixes(family: str):
    """Checks that opting into the original implementation still satisfies every target prefix distribution.
    :param family: Walk family whose sequential preparation is retained."""
    preparation = get_mirror_prep(family, sequential=True)
    num_sites = 6
    qubits_per_site = preparation.layout_class.qubits_per_site
    circuit = QuantumCircuit(qubits_per_site * num_sites + preparation.get_num_ancillas(num_sites))
    target = np.zeros(2 ** circuit.num_qubits, dtype=complex)
    indices = preparation.target_indices(num_sites)
    target[indices] = 1 / np.sqrt(len(indices))
    target = Statevector(target)
    counts = preparation.build_completion_counts(num_sites)
    for site in range(num_sites):
        layout = preparation.layout_class.at(num_sites, site)
        if site == num_sites - 1:
            preparation.finalize_registers(circuit, layout)
        else:
            preparation.prepare_site(circuit, counts, layout)
        qubits = list(range(qubits_per_site * (site + 1)))
        np.testing.assert_allclose(Statevector(circuit).probabilities(qubits), target.probabilities(qubits), atol=1e-12, rtol=0)


@mark.parametrize("family", ("motzkin", "fredkin"))
def test_subquadratic_cx_growth(family: str):
    """Guards against accidentally synthesizing the wide reflections or the recursion with quadratic CX cost.
    :param family: Walk family measured at two sizes beyond the base cases."""
    preparation = OneColorMotzkinMirrorPrep() if family == "motzkin" else OneColorFredkinMirrorPrep()
    circuits = [transpile(preparation.prepare(sites), basis_gates=["cx", "u"], optimization_level=0) for sites in (64, 256)]
    assert [circuit.num_qubits for circuit in circuits] == [preparation.layout_class.qubits_per_site * sites for sites in (64, 256)]
    assert circuits[1].count_ops()["cx"] < 7 * circuits[0].count_ops()["cx"]


@mark.parametrize("preparation_class", (OneColorMotzkinMirrorReversePrep, OneColorMotzkinMirrorReverseDepthPrep, OneColorFredkinMirrorReversePrep))
@mark.parametrize("num_sites", (2, 4, 6, 8))
def test_reverse_mirror_exact_state(preparation_class: type[ReverseMirrorPrep], num_sites: int):
    """Checks every amplitude and the borrowed workspace after reverse preparation in both Motzkin encodings.
    :param preparation_class: Reverse preparation chosen for its CX count or depth.
    :param num_sites: Even length small enough for full statevector verification."""
    preparation = preparation_class()
    circuit = preparation.prepare(num_sites)
    assert circuit.num_qubits == preparation.layout_class.qubits_per_site * num_sites
    assert preparation.get_num_ancillas(num_sites) == 0
    target = np.zeros(2 ** circuit.num_qubits, dtype=complex)
    indices = preparation.target_indices(num_sites)
    target[indices] = 1 / np.sqrt(len(indices))
    np.testing.assert_allclose(Statevector(circuit).data, target, atol=1e-12, rtol=0)
    if num_sites == 6:
        compiled = transpile(circuit, basis_gates=["cx", "rz", "sx", "x"], optimization_level=3, seed_transpiler=7)
        np.testing.assert_allclose(Statevector(compiled).data, target, atol=1e-12, rtol=0)


@mark.parametrize("preparation_class", (OneColorMotzkinMirrorReversePrep, OneColorMotzkinMirrorReverseDepthPrep, OneColorFredkinMirrorReversePrep))
def test_reverse_mirror_fidelity_at_forty(preparation_class: type[ReverseMirrorPrep]):
    """Contracts all target-path amplitudes using the effective emitted rotation angles and the actual midpoint state.
    This computes the full target overlap without enumerating paths or allocating an eighty-qubit statevector.
    :param preparation_class: Reverse circuit whose logical-state fidelity is evaluated at N=40."""
    preparation = preparation_class()
    walk = OneColorMotzkinDepthPrep() if preparation.has_flat_step else OneColorFredkinDepthPrep()
    counts = walk.build_completion_counts(40)
    overlaps = np.zeros(22)
    overlaps[0] = 1
    for remaining in range(1, 21):
        heights = range(remaining + 1) if preparation.has_flat_step else range(remaining % 2, remaining + 1, 2)
        controls = list(range(preparation.layout_class.get_counter_size(remaining)))
        if preparation.has_flat_step:
            first, second = preparation.get_reverse_angles(counts, remaining)
            first = apply_uniformly_controlled_ry_prefix(None, first, controls, 0)[:len(heights)] / 2
            second = apply_uniformly_controlled_ry_prefix(None, second, controls, 0)[:len(heights)]
            if preparation.activity_encoding:
                up, flat, down = np.sin(first) * np.sin(second), np.cos(first), np.sin(first) * np.cos(second)
            else:
                up, flat, down = np.sin(first), np.cos(first) * np.cos(second), np.cos(first) * np.sin(second)
        else:
            first = np.array([walk.up_step_angle(counts, remaining, height) for height in heights])
            first = apply_uniformly_controlled_ry_prefix(None, first, controls, 0)[:len(heights)] / 2
            up, flat, down = np.cos(first), np.zeros(len(heights)), np.sin(first)
        updated = np.zeros(22)
        for index, height in enumerate(heights):
            updated[height] = (up[index] * overlaps[height - 1] if height else 0) + flat[index] * overlaps[height] + down[index] * overlaps[height + 1]
        overlaps = updated
    normalization = sum(counts[20][height] for height in heights)
    midpoint = np.zeros(2 ** len(controls))
    midpoint[:len(heights)] = np.sqrt([counts[20][height] / normalization for height in heights])
    midpoint = Statevector(StatePreparation(midpoint)).data
    overlap = midpoint[:len(heights)] @ overlaps[list(heights)] / np.sqrt(normalization)
    assert abs(1 - abs(overlap) ** 2) <= 1e-10


@mark.parametrize("family", ("motzkin", "fredkin"))
@mark.parametrize("optimization_target", ("cx", "depth"))
def test_reverse_beats_sg_at_forty(family: str, optimization_target: str):
    """Checks that the selected unrestricted candidates beat SG on both measured resources at the requested size.
    :param family: Walk family measured using the common transpilation settings.
    :param optimization_target: Reverse preparation variant selected by the factory."""
    preparations = (get_mirror_prep(family, sequential=True), get_mirror_prep(family, optimization_target=optimization_target))
    circuits = [transpile(preparation.prepare(40), basis_gates=["cx", "rz", "sx", "x"], optimization_level=3, seed_transpiler=7)
                for preparation in preparations]
    assert circuits[1].count_ops()["cx"] < circuits[0].count_ops()["cx"]
    assert circuits[1].depth() < circuits[0].depth()
