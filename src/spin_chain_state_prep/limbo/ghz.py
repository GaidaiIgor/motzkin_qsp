"""Builds the GHZ state, the reference the colored-walk states are measured against in the resource plots.

A GHZ state spreads a single bit of correlation over the whole chain: it superposes the all-zero word with the all-one
word and nothing else, so every cut of it carries exactly one bit however long the chain grows and wherever the cut
falls. That makes it the floor the walk states stand on, theirs being superpositions of exponentially many words whose
cuts carry an entropy that grows with the chain."""

from qiskit import QuantumCircuit

__all__ = ["get_ghz_circuit"]


def get_ghz_circuit(num_qubits: int) -> QuantumCircuit:
    """Builds a GHZ preparation circuit of minimal depth on a chain of qubits.
    The one bit the state holds is copied outward in doubling steps, so every qubit already holding it copies into a
    fresh one at the same time and the chain fills in a logarithmic number of layers rather than a linear one. This
    costs no more than the linear chain does, either way spending one CX per qubit the bit has to reach.
    :param num_qubits: Number of qubits in the chain.
    :return: Quantum circuit preparing the GHZ state of that many qubits."""
    circuit = QuantumCircuit(num_qubits)
    circuit.h(0)
    span = 1
    while span < num_qubits:
        for source in range(min(span, num_qubits - span)):
            circuit.cx(source, source + span)
        span *= 2
    return circuit
