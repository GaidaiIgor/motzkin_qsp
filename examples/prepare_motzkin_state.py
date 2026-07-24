"""Reports transpiled resources for exact 2-colored Motzkin state circuits."""

from collections.abc import Iterable

from spin_chain_state_prep.preparation import ColoredMotzkinPrep, WalkStatePrep, get_motzkin_circuit


def report_resources(optimization_target: str, chain_lengths: Iterable[int], verify: bool):
    """Prepares exact circuits for a range of chain lengths and prints resource counts.
    :param optimization_target: Optimization target chosen from qubits, cx, or depth.
    :param chain_lengths: Chain lengths to prepare.
    :param verify: Whether to compare each transpiled circuit statevector with the exact target state."""
    for chain_length in chain_lengths:
        circuit = get_motzkin_circuit(chain_length, optimization_target)
        num_words = ColoredMotzkinPrep.build_completion_counts(chain_length)[chain_length][0]
        resource_info = WalkStatePrep.prepare_walk_state_info(circuit, chain_length, 3 * chain_length, num_words,
                                                              ColoredMotzkinPrep.target_indices(chain_length) if verify else None)
        report = "N={}: CX={}, depth={}".format(chain_length, resource_info["cx"], resource_info["depth"])
        if verify:
            report += ", fidelity={:.10f}".format(resource_info["fidelity"])
        print(report)


def prepare_opt_cx(chain_lengths: Iterable[int] = range(1, 21), verify: bool = False):
    """Reports resources for the CX-optimized Motzkin circuits.
    :param chain_lengths: Chain lengths to prepare.
    :param verify: Whether to compare each transpiled circuit statevector with the exact target state."""
    report_resources("cx", chain_lengths, verify)


def prepare_opt_depth(chain_lengths: Iterable[int] = range(1, 21), verify: bool = False):
    """Reports resources for the depth-optimized Motzkin circuits.
    :param chain_lengths: Chain lengths to prepare.
    :param verify: Whether to compare each transpiled circuit statevector with the exact target state."""
    report_resources("depth", chain_lengths, verify)


if __name__ == "__main__":
    chain_lengths = range(1, 21)
    verify = False

    prepare_opt_cx(chain_lengths, verify)
    # prepare_opt_depth(chain_lengths, verify)
