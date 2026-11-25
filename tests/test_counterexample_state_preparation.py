"""Checks the counterexample's exact amplitudes, sequential prefix probabilities, and linear resources."""
from math import sqrt

import numpy as np
from pytest import mark
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector

from spin_chain_state_prep.limbo.counterexample import OneColorMotzkinCounterexampleSGPrep


@mark.parametrize("num_sites", (2, 4, 6, 8))
@mark.parametrize("optimized", (False, True))
def test_exact_counterexample_state(num_sites: int, optimized: bool):
    """Checks all amplitudes against independently encoded words before and after the plot's transpilation.
    :param num_sites: Even chain length simulated exactly.
    :param optimized: Whether to synthesize into the CX/RZ/SX/X basis at optimization level three."""
    preparation = OneColorMotzkinCounterexampleSGPrep()
    circuit = preparation.prepare(num_sites)
    assert circuit.num_qubits == 2 * num_sites
    if optimized:
        circuit = transpile(circuit, basis_gates=["cx", "rz", "sx", "x"], optimization_level=3, seed_transpiler=7)
    half = num_sites // 2
    words = ["u" * height + "f" * (half - height) + "d" * height + "f" * (half - height) for height in range(half + 1)]
    indices = [sum({"f": 0, "u": 1, "d": 2}[step] << (2 * site) for site, step in enumerate(word)) for word in words]
    assert preparation.target_indices(num_sites) == indices
    target = np.zeros(2 ** circuit.num_qubits)
    target[indices] = 1 / sqrt(half + 1)
    np.testing.assert_allclose(Statevector(circuit).data, target, atol=1e-12, rtol=0)


def test_sequential_prefix_probabilities():
    """Checks the target marginal after each site is prepared and that every gate targets the next site."""
    circuit = OneColorMotzkinCounterexampleSGPrep().prepare(8)
    prefix = QuantumCircuit(16)
    words = ["u" * height + "f" * (4 - height) + "d" * height + "f" * (4 - height) for height in range(5)]
    for site, instruction in enumerate(circuit.data):
        qubits = [circuit.find_bit(qubit).index for qubit in instruction.qubits]
        assert qubits[-1] // 2 == site
        assert all(qubit // 2 < site for qubit in qubits[:-1])
        prefix.append(instruction.operation, qubits)
        target = np.zeros(2 ** 16)
        for word in words:
            index = sum({"f": 0, "u": 1, "d": 2}[step] << (2 * position) for position, step in enumerate(word[:site + 1]))
            target[index] += 1 / 5
        np.testing.assert_allclose(Statevector(prefix).probabilities(), target, atol=1e-12, rtol=0)


@mark.parametrize("num_sites", (2, 4, 10, 20, 40, 80))
def test_linear_counterexample_resources(num_sites: int):
    """Checks the measured resource scaling in the same native basis used by the figures.
    :param num_sites: Even chain length whose resources are measured."""
    circuit = transpile(OneColorMotzkinCounterexampleSGPrep().prepare(num_sites), basis_gates=["cx", "rz", "sx", "x"],
                        optimization_level=3, seed_transpiler=7)
    assert circuit.count_ops()["cx"] == 3 * num_sites // 2 - 2
    assert circuit.depth() <= 5 * num_sites
