"""Reports transpiled resources for exact 2-colored Fredkin state circuits."""

from spin_chain_state_prep.common import prepare_walk_state_info
from spin_chain_state_prep.opt_cx.fredkin import build_completion_counts, colored_fredkin_circuit_ancilla, target_indices


def main():
    """Prepares exact circuits for a local range of even chain lengths and prints resource counts."""
    chain_lengths = range(2, 21, 2)  # Fredkin (Dyck) words exist only for even chain lengths
    verify = False

    for chain_length in chain_lengths:
        circuit = colored_fredkin_circuit_ancilla(chain_length)
        num_words = build_completion_counts(chain_length)[chain_length][0]
        resource_info = prepare_walk_state_info(circuit, chain_length, 2 * chain_length, num_words,
                                                target_indices(chain_length) if verify else None)
        report = f"N={chain_length}: CX={resource_info['cx']}, depth={resource_info['depth']}"
        if verify:
            report += f", fidelity={resource_info['fidelity']:.10f}"
        print(report)


if __name__ == "__main__":
    main()
