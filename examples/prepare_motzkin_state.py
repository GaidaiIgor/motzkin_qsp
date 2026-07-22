"""Reports transpiled resources for exact 2-colored Motzkin state circuits."""

from collections.abc import Callable, Iterable

from qiskit import QuantumCircuit

from spin_chain_state_prep.common import build_motzkin_completion_counts, motzkin_target_indices, prepare_walk_state_info
from spin_chain_state_prep.opt_cx.motzkin import colored_motzkin_circuit_ancilla
from spin_chain_state_prep.opt_depth.motzkin import colored_motzkin_circuit as colored_motzkin_depth_circuit


CircuitBuilder = Callable[[int], QuantumCircuit]


def report_resources(build_circuit: CircuitBuilder, chain_lengths: Iterable[int], verify: bool):
    """Prepares exact circuits for a range of chain lengths and prints resource counts.
    :param build_circuit: Function building a Motzkin circuit for a chain length.
    :param chain_lengths: Chain lengths to prepare.
    :param verify: Whether to compare each transpiled circuit statevector with the exact target state."""
    for chain_length in chain_lengths:
        circuit = build_circuit(chain_length)
        num_words = build_motzkin_completion_counts(chain_length)[chain_length][0]
        resource_info = prepare_walk_state_info(circuit, chain_length, 3 * chain_length, num_words,
                                                motzkin_target_indices(chain_length) if verify else None)
        report = "N={}: CX={}, depth={}".format(chain_length, resource_info["cx"], resource_info["depth"])
        if verify:
            report += ", fidelity={:.10f}".format(resource_info["fidelity"])
        print(report)


def prepare_opt_cx(chain_lengths: Iterable[int] = range(1, 21), verify: bool = False):
    """Reports resources for the CX-optimized (opt_cx) Motzkin circuits.
    :param chain_lengths: Chain lengths to prepare.
    :param verify: Whether to compare each transpiled circuit statevector with the exact target state."""
    report_resources(colored_motzkin_circuit_ancilla, chain_lengths, verify)


def prepare_opt_depth(chain_lengths: Iterable[int] = range(1, 21), verify: bool = False):
    """Reports resources for the depth-optimized (opt_depth) Motzkin circuits.
    :param chain_lengths: Chain lengths to prepare.
    :param verify: Whether to compare each transpiled circuit statevector with the exact target state."""
    report_resources(colored_motzkin_depth_circuit, chain_lengths, verify)


if __name__ == "__main__":
    chain_lengths = range(1, 21)
    verify = False

    prepare_opt_cx(chain_lengths, verify)
    # prepare_opt_depth(chain_lengths, verify)
