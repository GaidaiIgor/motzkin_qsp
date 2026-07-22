"""Reports transpiled resources for exact 2-colored Motzkin state circuits."""

from collections.abc import Callable, Iterable

from qiskit import QuantumCircuit

from spin_chain_state_prep.common import motzkin_target_indices, prepare_walk_state_info
from spin_chain_state_prep.opt_cx.motzkin import build_completion_counts as build_opt_cx_counts
from spin_chain_state_prep.opt_cx.motzkin import colored_motzkin_circuit_ancilla
from spin_chain_state_prep.opt_depth.motzkin import build_completion_counts as build_opt_depth_counts
from spin_chain_state_prep.opt_depth.motzkin import colored_motzkin_circuit as colored_motzkin_depth_circuit


CircuitBuilder = Callable[[int], QuantumCircuit]
CountBuilder = Callable[[int], list[list[int]]]


def report_resources(build_circuit: CircuitBuilder, build_counts: CountBuilder, chain_lengths: Iterable[int], verify: bool):
    """Prepares exact circuits for a range of chain lengths and prints resource counts.
    :param build_circuit: Function building a Motzkin circuit for a chain length.
    :param build_counts: Function building the corresponding completion-count table.
    :param chain_lengths: Chain lengths to prepare.
    :param verify: Whether to compare each transpiled circuit statevector with the exact target state."""
    for chain_length in chain_lengths:
        circuit = build_circuit(chain_length)
        num_words = build_counts(chain_length)[chain_length][0]
        resource_info = prepare_walk_state_info(circuit, chain_length, 3 * chain_length, num_words,
                                                motzkin_target_indices(chain_length) if verify else None)
        report = f"N={chain_length}: CX={resource_info['cx']}, depth={resource_info['depth']}"
        if verify:
            report += f", fidelity={resource_info['fidelity']:.10f}"
        print(report)


def prepare_opt_cx(chain_lengths: Iterable[int] = range(1, 21), verify: bool = False):
    """Reports resources for the CX-optimized (opt_cx) Motzkin circuits.
    :param chain_lengths: Chain lengths to prepare.
    :param verify: Whether to compare each transpiled circuit statevector with the exact target state."""
    report_resources(colored_motzkin_circuit_ancilla, build_opt_cx_counts, chain_lengths, verify)


def prepare_opt_depth(chain_lengths: Iterable[int] = range(1, 21), verify: bool = False):
    """Reports resources for the depth-optimized (opt_depth) Motzkin circuits.
    :param chain_lengths: Chain lengths to prepare.
    :param verify: Whether to compare each transpiled circuit statevector with the exact target state."""
    report_resources(colored_motzkin_depth_circuit, build_opt_depth_counts, chain_lengths, verify)


if __name__ == "__main__":
    chain_lengths = range(1, 21)
    verify = False

    # prepare_opt_cx(chain_lengths, verify)
    prepare_opt_depth(chain_lengths, verify)
