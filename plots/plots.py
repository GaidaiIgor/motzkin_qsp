"""Plots transpiled resource counts for optimized Motzkin and Fredkin state-preparation circuits."""

from collections.abc import Iterable
from pathlib import Path

import matplotlib

matplotlib.use("QtAgg")
import matplotlib.pyplot as plt

from spin_chain_state_prep.preparation import WalkStatePrep, get_fredkin_circuit, get_motzkin_circuit


def plot_stat(state_type: str, opt_target: str | Iterable[str], stat: str):
    """Plots and saves a transpiled circuit statistic against the number of chain sites.
    :param state_type: Spin-chain state family, either motzkin or fredkin.
    :param opt_target: Circuit optimization target or targets, chosen from qubits, cx, or depth.
    :param stat: Resource statistic to plot, chosen from cx or depth."""
    stat_labels = {"cx": "CX Count", "depth": "Circuit Depth"}
    get_circuit, num_sites = {"motzkin": (get_motzkin_circuit, range(1, 21)), "fredkin": (get_fredkin_circuit, range(2, 21, 2))}[state_type]
    opt_targets = [opt_target] if isinstance(opt_target, str) else list(opt_target)
    figure, axes = plt.subplots(figsize=(12.8, 9.6))
    max_value = 0
    for target in opt_targets:
        values = [WalkStatePrep.prepare_walk_state_info(get_circuit(site_count, target))[stat] for site_count in num_sites]
        max_value = max(max_value, max(values))
        label = "cx/depth" if state_type == "fredkin" and target == "cx" else target
        axes.plot(num_sites, values, marker="o", label=f"{label}-optimized")

    tick_step = axes.get_yticks()[1] - axes.get_yticks()[0]
    axes.set_ylim(top=(max_value // tick_step + 1) * tick_step)
    axes.set_xlabel("Number of Sites", fontsize=20)
    axes.set_ylabel(stat_labels[stat], fontsize=20)
    axes.set_xticks(range(5, max(num_sites) + 1, 5))
    axes.tick_params(labelsize=20)
    axes.grid(alpha=0.3)
    axes.legend(fontsize=20)
    figure.tight_layout()

    output_dir = Path(__file__).resolve().parent / "out"
    output_dir.mkdir(exist_ok=True)
    figure.savefig(output_dir / "{}_opt_{}_{}.png".format(state_type, "_".join(opt_targets), stat), dpi=300)
    plt.show()
    plt.close(figure)


if __name__ == "__main__":
    plot_stat("motzkin", ["qubits", "cx", "depth"], "depth")
