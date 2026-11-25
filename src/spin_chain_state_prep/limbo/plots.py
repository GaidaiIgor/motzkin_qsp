"""Plots the half-chain entanglement entropy of the walk states and of GHZ against the number of chain sites."""

from fractions import Fraction
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("QtAgg")
import matplotlib.pyplot as plt

from spin_chain_state_prep.limbo.curves import write_curve_csv
from spin_chain_state_prep.limbo.entropy import get_entanglement_entropy, get_mirror_entanglement_entropy, get_weighted_entanglement_entropy

# The weight the area-weighted chain is drawn at. Above one it prices the walk onto the paths of the largest area it
# can enclose, which is the phase whose cuts carry an entropy growing with the length of the chain.
AREA_WEIGHT = Fraction(2)


def plot_middle_entropy():
    """Plots and saves the entropy across the middle of the chain against its length, one curve per state.
    The two bits a walk state is named for pick its curve, exactly as in the CX and depth plots: the family sets the
    color and the number of colors the line style, and a mirror chain takes both from the colorless walk it reflects,
    its triangular marker being what sets it apart and its place straight after that walk being where the two are read
    against each other. An area-weighted chain is read against the walk it deforms the same way, from the place after
    it and the square marker. GHZ belongs to no family and is drawn in black, as the reference the walks are measured
    against."""
    figure, axes = plt.subplots(figsize=(12.8, 9.6))
    all_sites, even_sites = range(2, 41), range(2, 41, 2)
    curve_values = {}
    # A Fredkin word always steps, so it exists only on chains of even length, where a Motzkin word exists on any. A
    # mirror chain needs a right half as long as its left one, so it too exists only on even chains, whatever family
    # it reflects.
    for family, color, site_counts in (("motzkin", "tab:blue", all_sites), ("fredkin", "tab:red", even_sites)):
        curves = [(f"{family}_1", partial(get_entanglement_entropy, f"{family}_1"), site_counts, "--", "o"),
                  (f"m_{family}_1", partial(get_mirror_entanglement_entropy, family), even_sites, "--", "^"),
                  (f"{family}_2", partial(get_entanglement_entropy, f"{family}_2"), site_counts, "-", "o")]
        # The area weight is carried by the Motzkin family alone, that being the family the weighted state is built on.
        if family == "motzkin":
            curves.append((f"w_{family}_2 (t={AREA_WEIGHT})", partial(get_weighted_entanglement_entropy, family, 2, AREA_WEIGHT), site_counts, "-", "s"))
        for label, entropy_of, sites, line_style, marker in curves:
            curve_values[label] = {count: entropy_of(count, count // 2) for count in sites}
            axes.plot(sites, list(curve_values[label].values()), color=color, marker=marker, linestyle=line_style, label=label)
    # A GHZ state superposes two words alone, so every cut of it carries one bit however long the chain grows.
    curve_values["ghz"] = dict.fromkeys(all_sites, 1)
    axes.plot(all_sites, list(curve_values["ghz"].values()), color="black", marker="o", label="ghz")

    axes.set_xticks(range(5, max(all_sites) + 1, 5))
    # A volume law outgrows every scale the sublinear curves can be read on, so the picture is cut where the chains
    # carrying one leave them behind. What they show past the cut is their slope, not where they end up, and that
    # slope is already set by the time they run off the top.
    axes.set_ylim(0, 10)
    axes.set_xlabel("Number of Sites", fontsize=20)
    axes.set_ylabel("Entanglement Entropy (bits)", fontsize=20)
    axes.tick_params(labelsize=20)
    axes.grid(alpha=0.3)
    axes.legend(fontsize=20)
    figure.tight_layout()

    # The three pictures of this comparison belong together, so this one is written beside the CX and depth ones.
    output_dir = Path(__file__).resolve().parents[3] / "plots" / "out"
    output_dir.mkdir(exist_ok=True)
    figure.savefig(output_dir / "walk_variants_entropy.png", dpi=300)
    write_curve_csv(output_dir / "walk_variants_entropy.csv", all_sites, curve_values)
    plt.show()
    plt.close(figure)


if __name__ == "__main__":
    plot_middle_entropy()
