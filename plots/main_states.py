"""Plots SG resources and best-available resource and entropy curves, optionally adding the Motzkin height-sector counterexample."""
from fractions import Fraction
from functools import cache, partial
from pathlib import Path

import matplotlib
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

matplotlib.use("QtAgg")
import matplotlib.pyplot as plt

from spin_chain_state_prep.limbo.alt_prep import OneColorFredkinDepthPrep, OneColorMotzkinDepthPrep
from spin_chain_state_prep.limbo.counterexample import OneColorMotzkinCounterexampleSGPrep
from spin_chain_state_prep.limbo.curves import write_curve_csv
from spin_chain_state_prep.limbo.entropy import get_entanglement_entropy, get_mirror_entanglement_entropy, \
    get_negative_mirror_entanglement_entropy, get_weighted_entanglement_entropy
from spin_chain_state_prep.limbo.mirror import get_mirror_prep
from spin_chain_state_prep.limbo.negative_mirror import OneColorNegativeFredkinMirrorPrep, OneColorNegativeMotzkinMirrorPrep, \
    OneColorNegativeFredkinMirrorSGPrep, OneColorNegativeMotzkinMirrorSGPrep
from spin_chain_state_prep.limbo.weighted import WeightedFredkinPrep, WeightedMotzkinCXPrep, WeightedMotzkinPrep
from spin_chain_state_prep.preparation import FredkinAncillaPrep, FredkinQubitPrep, MotzkinCXPrep, MotzkinDepthPrep, MotzkinQubitPrep, WalkStatePrep

MAIN_STATES = ("uncolored", "2-colored", "area-weighted")
SYMMETRIC_STATES = ("uncolored", "2-colored", "symmetric", "symmetric-negative")
SG_COLORS = {"uncolored": "red", "2-colored": "green", "symmetric": "purple", "symmetric-negative": "darkorange", "area-weighted": "blue"}
DASHED = ("area-weighted", "symmetric-negative")


def plot_main_states(stat: str, labels: tuple[str, ...] = MAIN_STATES, name: str = "main_states"):
    """Overlays the SG resources of the chosen Motzkin and Fredkin state variants with state-color and family-marker legend entries.
    :param stat: Resource statistic to plot, cx or depth.
    :param labels: Labels of the state variants to plot, as named in get_curve_data.
    :param name: Prefix of the saved figure's file name, which is followed by the statistic."""
    figure, axes = plt.subplots(figsize=(12.8, 9.6))
    curves = {family: get_curve_data(family, stat, True, False, labels) for family in ("motzkin", "fredkin")}
    markers = {"motzkin": "o", "fredkin": "^"}
    for family, family_curves in curves.items():
        for label, color, site_counts, values in family_curves:
            axes.plot(site_counts, values, color=color, marker=markers[family], linestyle=(0, (4, 4)) if label in DASHED else "-", linewidth=3,
                      markersize=12)
    maximum = max(max(values) for family_curves in curves.values() for _, _, _, values in family_curves)
    ticks = MaxNLocator(nbins=6, integer=True).tick_values(0, maximum)
    axes.set_yticks(ticks)
    axes.set_ylim(0, ticks[-1])
    axes.set_xticks(range(5, 41, 5))
    axes.set_xlim(0, 42)
    axes.set_xlabel("Number of sites", fontsize=30)
    axes.set_ylabel({"cx": "CX Count", "depth": "Circuit Depth"}[stat], fontsize=30)
    axes.tick_params(labelsize=30)
    axes.grid(alpha=0.3)
    handles = [Line2D([], [], color=color, linestyle=(0, (4, 4)) if label in DASHED else "-", linewidth=3, label=label)
               for label, color, _, _ in curves["motzkin"]]
    handles += [Line2D([], [], color="black", marker=marker, linestyle="none", label=family.capitalize()) for family, marker in markers.items()]
    axes.legend(handles=handles, loc="upper left", fontsize=30, markerscale=2)
    figure.tight_layout()
    output_dir = Path(__file__).resolve().parent / "out"
    output_dir.mkdir(exist_ok=True)
    figure.savefig(output_dir / f"{name}_{stat}.png", dpi=300)
    plt.show()
    plt.close(figure)


def plot_stat(family: str, stat: str, sequential: bool = True, include_counterexample: bool = False):
    """Plots the family's resource or entropy curves through 40 sites, optionally adding the Motzkin counterexample.
    :param family: Walk family to compare, chosen from motzkin or fredkin.
    :param stat: Statistic to plot, chosen from cx, depth, or entropy.
    :param sequential: Whether to use the existing SG circuits instead of comparing every available preparation.
    :param include_counterexample: Whether to add the counterexample to a Motzkin SG resource figure and save it with a _new suffix."""
    curves = get_curve_data(family, stat, sequential, include_counterexample)
    figure, axes = plt.subplots(figsize=(12.8, 9.6))
    for label, color, site_counts, values in curves:
        axes.plot(site_counts, values, color=color, marker="o", linestyle=(0, (4, 4)) if stat != "entropy" and label == "area-weighted" else "-", label=label)
    axes.set_xscale("linear")
    axes.set_yscale("linear")
    axes.set_ylim(bottom=0)
    axes.set_xticks(range(5, 41, 5))
    if stat != "entropy":
        other_curves = get_curve_data("fredkin" if family == "motzkin" else "motzkin", stat, sequential, False)
        maximum = max(max(values) for _, _, _, values in curves + other_curves)
        ticks = MaxNLocator(nbins=6, integer=True).tick_values(0, maximum)
        axes.set_yticks(ticks)
        axes.set_ylim(0, ticks[-1])
        axes.set_xlim(0, 42)
    font_size = 20 if stat == "entropy" else 30
    axes.set_xlabel("Number of sites", fontsize=font_size)
    axes.set_ylabel({"cx": "CX Count", "depth": "Circuit Depth", "entropy": "Entanglement Entropy (bits)"}[stat], fontsize=font_size)
    axes.tick_params(labelsize=font_size)
    axes.grid(alpha=0.3)
    axes.legend(loc="upper left", fontsize=font_size)
    figure.tight_layout()
    output_dir = Path(__file__).resolve().parent / "out"
    output_dir.mkdir(exist_ok=True)
    suffix = f"sg_{stat}" if sequential and stat != "entropy" else stat
    if include_counterexample:
        suffix += "_new"
    figure.savefig(output_dir / f"{family}_{suffix}.png", dpi=300)
    if stat == "entropy":
        curve_values = {label: dict(zip(site_counts, values)) for label, _, site_counts, values in curves}
        write_curve_csv(output_dir / f"{family}_{stat}.csv", range(1, 41) if family == "motzkin" else range(2, 41, 2), curve_values)
    plt.show()
    plt.close(figure)


def get_curve_data(family: str, stat: str, sequential: bool, include_counterexample: bool, labels: tuple[str, ...] = MAIN_STATES) \
        -> list[tuple[str, str, range, list[float]]]:
    """Collects the displayed curves to measure matching resource scales across both walk families.
    :param family: Walk family to compare, motzkin or fredkin.
    :param stat: Resource or entropy statistic to measure.
    :param sequential: Whether to restrict preparations to the existing SG implementations.
    :param include_counterexample: Whether to append the Motzkin SG counterexample curve.
    :param labels: State variants to keep in SG resource curves, which are the only curves measured for a subset of the variants.
    :return: Legend labels, colors, site ranges and measured values for each displayed curve."""
    variants = {"motzkin": (OneColorMotzkinDepthPrep, MotzkinDepthPrep, OneColorNegativeMotzkinMirrorSGPrep, WeightedMotzkinPrep),
                "fredkin": (OneColorFredkinDepthPrep, FredkinAncillaPrep, OneColorNegativeFredkinMirrorSGPrep, WeightedFredkinPrep)}
    uncolored, colored, negative_mirror, weighted = variants[family]
    sites, even_sites = range(1, 41) if family == "motzkin" else range(2, 41, 2), range(2, 41, 2)
    curves = (("uncolored", uncolored, sites), ("2-colored", colored, sites), ("symmetric", type(get_mirror_prep(family, sequential=True)), even_sites),
              ("symmetric-negative", negative_mirror, even_sites), ("area-weighted", weighted, sites))
    alternatives = {"2-colored": (MotzkinCXPrep, MotzkinQubitPrep) if family == "motzkin" else (FredkinQubitPrep,),
                    "symmetric": (type(get_mirror_prep(family, optimization_target="depth" if stat == "depth" else "cx")),)}
    alternatives["symmetric-negative"] = (OneColorNegativeMotzkinMirrorPrep,) if family == "motzkin" else (OneColorNegativeFredkinMirrorPrep,)
    alternatives["area-weighted"] = (WeightedMotzkinCXPrep,) if family == "motzkin" else ()
    entropy_functions = (partial(get_entanglement_entropy, f"{family}_1"), partial(get_entanglement_entropy, f"{family}_2"))
    entropy_functions += (partial(get_mirror_entanglement_entropy, family), partial(get_negative_mirror_entanglement_entropy, family),
                          partial(get_weighted_entanglement_entropy, family, 2, Fraction(2)))
    colors = ("tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple")
    if sequential and stat != "entropy":
        kept = [index for index, (label, _, _) in enumerate(curves) if label in labels]
        curves, entropy_functions = [curves[index] for index in kept], [entropy_functions[index] for index in kept]
        colors = [SG_COLORS[label] for label, _, _ in curves]
    curve_data = []
    for (label, preparation, site_counts), color, entropy_of in zip(curves, colors, entropy_functions):
        candidates = (preparation,) if sequential else (preparation,) + alternatives.get(label, ())
        values = [entropy_of(count, count // 2) if stat == "entropy" else min(get_resource_info(candidate, count)[stat] for candidate in candidates)
                  for count in site_counts]
        curve_data.append((label, color, site_counts, values))
    if include_counterexample:
        values = [get_resource_info(OneColorMotzkinCounterexampleSGPrep, count)[stat] for count in even_sites]
        curve_data.append(("counterexample", "black", even_sites, values))
    return curve_data


@cache
def get_resource_info(preparation_class: type, num_sites: int) -> dict[str, int | float]:
    """Caches transpiled circuit resources for a preparation class, using t=2 for area-weighted states.
    :param preparation_class: Available circuit preparation class to measure.
    :param num_sites: Number of sites in the target state.
    :return: Transpiled CX count, depth and qubit count."""
    preparation = preparation_class(Fraction(2)) if preparation_class in (WeightedMotzkinPrep, WeightedMotzkinCXPrep, WeightedFredkinPrep) \
        else preparation_class()
    return WalkStatePrep.prepare_walk_state_info(preparation.prepare(num_sites))


if __name__ == "__main__":
    for statistic in ("cx", "depth"):
        plot_main_states(statistic)
        plot_main_states(statistic, SYMMETRIC_STATES, "symmetric_states")
        for state_family in ("motzkin", "fredkin"):
            plot_stat(state_family, statistic)
            if state_family == "motzkin":
                plot_stat(state_family, statistic, include_counterexample=True)
    for state_family in ("motzkin", "fredkin"):
        plot_stat(state_family, "entropy")
