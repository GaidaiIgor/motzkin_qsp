"""Reports transpiled resources for exact 2-colored Fredkin state circuits."""

from collections.abc import Iterable

from spin_chain_state_prep.preparation import ColoredFredkinPrep, WalkStatePrep, get_fredkin_circuit


def report_resources(optimization_target: str, chain_lengths: Iterable[int], verify: bool):
    """Prepares exact circuits for a range of even chain lengths and prints resource counts.
    :param optimization_target: Optimization target chosen from qubits, cx, or depth.
    :param chain_lengths: Even chain lengths to prepare.
    :param verify: Whether to compare each transpiled circuit statevector with the exact target state."""
    for chain_length in chain_lengths:
        circuit = get_fredkin_circuit(chain_length, optimization_target)
        resource_info = WalkStatePrep.prepare_walk_state_info(circuit, ColoredFredkinPrep.target_indices(chain_length) if verify else None)
        report = "N={}: CX={}, depth={}".format(chain_length, resource_info["cx"], resource_info["depth"])
        if verify:
            report += ", fidelity={:.10f}".format(resource_info["fidelity"])
        print(report)


if __name__ == "__main__":
    chain_lengths = range(2, 21, 2)  # Fredkin (Dyck) words exist only for even chain lengths
    verify = False

    report_resources("cx", chain_lengths, verify)  # the depth target coincides with cx for Fredkin
    # report_resources("qubits", chain_lengths, verify)
