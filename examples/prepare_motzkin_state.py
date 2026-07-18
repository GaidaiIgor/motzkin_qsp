"""Reports transpiled resources for exact 2-colored Motzkin state circuits."""

from spin_chain_state_prep.prep.opt_cx.motzkin import prepare_motzkin_state_info as prepare_opt_cx_state_info
from spin_chain_state_prep.prep.opt_depth.motzkin import prepare_motzkin_state_info as prepare_opt_depth_state_info


def report_resources(prepare_state_info, chain_lengths, verify):
    """Prepares exact circuits for a range of chain lengths and prints resource counts.
    :param prepare_state_info: Function preparing a Motzkin circuit for a chain length and returning its resource report.
    :param chain_lengths: Chain lengths to prepare.
    :param verify: Whether to compare each transpiled circuit statevector with the exact target state."""
    for chain_length in chain_lengths:
        resource_info = prepare_state_info(chain_length, verify)
        report = f"N={chain_length}: CX={resource_info["cx"]}, depth={resource_info["depth"]}"
        if verify:
            report += f", fidelity={resource_info["fidelity"]:.10f}"
        print(report)


def prepare_opt_cx(chain_lengths=range(1, 21), verify=False):
    """Reports resources for the CX-optimized (prep/opt_cx) Motzkin circuits.
    :param chain_lengths: Chain lengths to prepare.
    :param verify: Whether to compare each transpiled circuit statevector with the exact target state."""
    report_resources(prepare_opt_cx_state_info, chain_lengths, verify)


def prepare_opt_depth(chain_lengths=range(1, 21), verify=False):
    """Reports resources for the depth-optimized (prep/opt_depth) Motzkin circuits.
    :param chain_lengths: Chain lengths to prepare.
    :param verify: Whether to compare each transpiled circuit statevector with the exact target state."""
    report_resources(prepare_opt_depth_state_info, chain_lengths, verify)


if __name__ == "__main__":
    chain_lengths = range(1, 21)
    verify = False

    # prepare_opt_cx(chain_lengths, verify)
    prepare_opt_depth(chain_lengths, verify)
