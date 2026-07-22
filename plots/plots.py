"""Plots transpiled resource counts for optimized Motzkin state-preparation circuits."""

from collections.abc import Iterable
from pathlib import Path

import matplotlib

matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from spin_chain_state_prep.common import build_motzkin_completion_counts, prepare_walk_state_info
from spin_chain_state_prep.opt_qubits.motzkin import colored_motzkin_circuit as colored_motzkin_qubit_circuit
from spin_chain_state_prep.opt_cx.motzkin import colored_motzkin_circuit_ancilla as colored_motzkin_cx_circuit
from spin_chain_state_prep.opt_depth.motzkin import colored_motzkin_circuit as colored_motzkin_depth_circuit


def plot_stat(opt_target: str | Iterable[str], stat: str):
    """Plots and saves a transpiled circuit statistic against the number of Motzkin-chain sites.
    :param opt_target: Circuit optimization target or targets, chosen from qubits, cx, or depth.
    :param stat: Resource statistic to plot, chosen from cx or depth."""
    circuit_builders = {"qubits": colored_motzkin_qubit_circuit, "cx": colored_motzkin_cx_circuit, "depth": colored_motzkin_depth_circuit}
    stat_labels = {"cx": "CX Count", "depth": "Circuit Depth"}
    opt_targets = [opt_target] if isinstance(opt_target, str) else list(opt_target)
    num_sites = range(1, 21)
    figure, axes = plt.subplots()
    for target in opt_targets:
        values = []
        for site_count in num_sites:
            circuit = circuit_builders[target](site_count)
            num_words = build_motzkin_completion_counts(site_count)[site_count][0]
            values.append(prepare_walk_state_info(circuit, site_count, 3 * site_count, num_words, None)[stat])
        axes.plot(num_sites, values, marker="o", label=f"{target}-optimized")

    axes.set_title(f"{stat_labels[stat]} vs Number of Sites", fontsize=20)
    axes.set_xlabel("Number of Sites", fontsize=20)
    axes.set_ylabel(stat_labels[stat], fontsize=20)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.tick_params(labelsize=20)
    axes.grid(alpha=0.3)
    axes.legend(fontsize=20)
    figure.tight_layout()

    output_dir = Path(__file__).resolve().parent / "out"
    output_dir.mkdir(exist_ok=True)
    figure.savefig(output_dir / "motzkin_opt_{}_{}.png".format("_".join(opt_targets), stat), dpi=300)
    figure.canvas.manager.window.showMaximized()
    plt.show()
    plt.close(figure)


if __name__ == "__main__":
    plot_stat(["qubits", "cx", "depth"], "cx")
