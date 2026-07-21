"""Reports transpiled resources for exact 2-colored Fredkin state circuits."""

from spin_chain_state_prep.prep.opt_cx.fredkin import prepare_fredkin_state_info

def main():
    """Prepares exact circuits for a local range of even chain lengths and prints resource counts."""
    chain_lengths = range(2, 21, 2)  # Fredkin (Dyck) words exist only for even chain lengths
    verify = False

    for chain_length in chain_lengths:
        resource_info = prepare_fredkin_state_info(chain_length, verify)
        report = f"N={chain_length}: CX={resource_info['cx']}, depth={resource_info['depth']}"
        if verify:
            report += f", fidelity={resource_info['fidelity']:.10f}"
        print(report)


if __name__ == "__main__":
    main()
