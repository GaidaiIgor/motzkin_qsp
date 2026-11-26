"""Compares transpiled resource counts of Motzkin and Fredkin optimization targets, one figure per statistic."""

from pathlib import Path

import matplotlib

matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from spin_chain_state_prep.preparation import WalkStatePrep, get_fredkin_circuit, get_motzkin_circuit


def plot_stat(stat: str):
    """Plots and saves a circuit statistic for both families, encoding optimization targets by color and families by marker.
    :param stat: Resource statistic to plot, chosen from cx or depth."""
    stat_labels = {"cx": "CX Count", "depth": "Circuit Depth"}
    figure, axes = plt.subplots(figsize=(12.8, 9.6))
    for get_circuit, num_sites, marker, targets in (
        (get_motzkin_circuit, range(1, 41), "o", {"qubits": "red", "cx": "green", "depth": "blue"}),
        (get_fredkin_circuit, range(2, 41, 2), "^", {"qubits": "red", "cx": "blue"})):
        for target, color in targets.items():
            values = [WalkStatePrep.prepare_walk_state_info(get_circuit(site_count, target))[stat] for site_count in num_sites]
            axes.plot(num_sites, values, marker=marker, color=color, linewidth=3, markersize=12)

    axes.set_ylim(0, {"cx": 10000, "depth": 14000}[stat])
    axes.set_xlabel("Number of sites", fontsize=30)
    axes.set_ylabel(stat_labels[stat], fontsize=30)
    axes.set_xticks(range(5, 41, 5))
    axes.tick_params(labelsize=30)
    axes.grid(alpha=0.3)
    color_handles = [Line2D([], [], color=color, linewidth=3, label=label) for color, label in (("blue", "Depth"), ("green", "CX"), ("red", "Qubits"))]
    marker_handles = [Line2D([], [], color="black", marker=marker, linestyle="none", label=label)
                      for marker, label in (("o", "Motzkin"), ("^", "Fredkin"))]
    axes.legend(handles=color_handles + marker_handles, loc="upper left", fontsize=30, markerscale=2)
    figure.tight_layout()

    output_dir = Path(__file__).resolve().parent / "out"
    output_dir.mkdir(exist_ok=True)
    figure.savefig(output_dir / f"targets_{stat}.png", dpi=300)
    plt.show()
    plt.close(figure)


if __name__ == "__main__":
    for statistic in ("cx", "depth"):
        plot_stat(statistic)
