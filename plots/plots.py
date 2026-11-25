"""Plots transpiled resource counts for the depth-optimized preparations of the walk states and of GHZ."""

from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("QtAgg")
import matplotlib.pyplot as plt

from spin_chain_state_prep.preparation import WalkStatePrep
from spin_chain_state_prep.limbo.alt_prep import get_walk_prep
from spin_chain_state_prep.limbo.curves import write_curve_csv
from spin_chain_state_prep.limbo.ghz import get_ghz_circuit
from spin_chain_state_prep.limbo.mirror import get_mirror_prep
from spin_chain_state_prep.limbo.weighted import WeightedMotzkinPrep

# The weight the area-weighted chain is drawn at. Above one it prices the walk onto the paths of the largest area it
# can enclose, which is the phase whose cuts carry an entropy growing with the length of the chain.
AREA_WEIGHT = Fraction(2)


def plot_stat(stat: str):
    """Plots and saves a transpiled circuit statistic against the number of chain sites, one curve per state.
    The two bits a walk state is named for pick its curve: the family sets the color and the number of colors the line
    style. A mirror chain belongs to its family like any other, so it takes that family's color and the dashed line of
    a colorless walk; the reflection that closes it is a third thing to tell, and the triangular marker is what tells
    it. An area-weighted chain is a 2-colored walk like any other and takes that curve's color and solid line, the
    square marker being what tells the weight, and is drawn straight after the walk it deforms. GHZ belongs to no
    family and is drawn in black, as the reference the walks are measured against.
    :param stat: Resource statistic to plot, chosen from cx or depth."""
    stat_labels = {"cx": "CX Count", "depth": "Circuit Depth"}
    figure, axes = plt.subplots(figsize=(12.8, 9.6))
    all_sites, even_sites = range(2, 41), range(2, 41, 2)
    curve_values = {}
    # A Fredkin word always steps, so it exists only on chains of even length, where a Motzkin word exists on any. A
    # mirror chain needs a right half as long as its left one, so it too exists only on even chains, whatever family
    # it reflects.
    for family, color, site_counts in (("motzkin", "tab:blue", all_sites), ("fredkin", "tab:red", even_sites)):
        curves = [(f"{family}_1", get_walk_prep(f"{family}_1"), site_counts, "--", "o"),
                  (f"m_{family}_1", get_mirror_prep(family, optimization_target=stat), even_sites, "--", "^"),
                  (f"{family}_2", get_walk_prep(f"{family}_2"), site_counts, "-", "o")]
        # The area weight is carried by the Motzkin family alone, that being the family the weighted state is built on.
        if family == "motzkin":
            curves.append((f"w_{family}_2 (t={AREA_WEIGHT})", WeightedMotzkinPrep(AREA_WEIGHT), site_counts, "-", "s"))
        for label, preparation, sites, line_style, marker in curves:
            values = [WalkStatePrep.prepare_walk_state_info(preparation.prepare(count))[stat] for count in sites]
            curve_values[label] = dict(zip(sites, values))
            # A chain with a single word is written with no CX at all, which a logarithmic axis has nowhere to put;
            # leaving that point out as a gap starts the curve where the state first has something to prepare. The
            # two-site 1-colored Fredkin chain is one such, and so is the two-site Fredkin mirror. The table written
            # beside the figure keeps the count itself, that gap being the axis's own and not the state's.
            axes.plot(sites, [value or float("nan") for value in values], color=color, marker=marker, linestyle=line_style, label=label)
    # A GHZ state spends one qubit per site, so a chain of this many sites is a chain of that many qubits for it.
    ghz_values = [WalkStatePrep.prepare_walk_state_info(get_ghz_circuit(sites))[stat] for sites in all_sites]
    curve_values["ghz"] = dict(zip(all_sites, ghz_values))
    axes.plot(all_sites, ghz_values, color="black", marker="o", label="ghz")

    # Both statistics run over four decades, which only a logarithmic axis holds without burying the smallest curves.
    axes.set_yscale("log")
    axes.set_xticks(range(5, max(all_sites) + 1, 5))
    axes.set_xlabel("Number of Sites", fontsize=20)
    axes.set_ylabel(stat_labels[stat], fontsize=20)
    axes.tick_params(labelsize=20)
    axes.grid(alpha=0.3)
    axes.legend(fontsize=20)
    figure.tight_layout()

    output_dir = Path(__file__).resolve().parent / "out"
    output_dir.mkdir(exist_ok=True)
    figure.savefig(output_dir / f"walk_variants_{stat}.png", dpi=300)
    write_curve_csv(output_dir / f"walk_variants_{stat}.csv", all_sites, curve_values)
    plt.show()
    plt.close(figure)


if __name__ == "__main__":
    plot_stat("cx")
    plot_stat("depth")
