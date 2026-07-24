"""Reports transpiled resources for exact 2-colored Fredkin state circuits."""

from spin_chain_state_prep.preparation import ColoredFredkinPrep, WalkStatePrep, get_fredkin_circuit


def main():
    """Prepares exact circuits for a local range of even chain lengths and prints resource counts."""
    chain_lengths = range(2, 21, 2)  # Fredkin (Dyck) words exist only for even chain lengths
    verify = False

    for chain_length in chain_lengths:
        circuit = get_fredkin_circuit(chain_length)
        num_words = ColoredFredkinPrep.build_completion_counts(chain_length)[chain_length][0]
        resource_info = WalkStatePrep.prepare_walk_state_info(circuit, chain_length, 2 * chain_length, num_words,
                                                              ColoredFredkinPrep.target_indices(chain_length) if verify else None)
        report = "N={}: CX={}, depth={}".format(chain_length, resource_info["cx"], resource_info["depth"])
        if verify:
            report += ", fidelity={:.10f}".format(resource_info["fidelity"])
        print(report)


if __name__ == "__main__":
    main()
