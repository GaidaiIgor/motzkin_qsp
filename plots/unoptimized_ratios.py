"""Measures and extrapolates unoptimized CX and depth ratios of uniform 2-colored and uncolored Motzkin or Fredkin SG circuits, the
2-colored Motzkin circuits for both their CX- and depth-optimized targets."""

import json
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
from qiskit import __version__ as qiskit_version, transpile

from cx_fits import fit_counts
from motzkin_cx_ratio import draw_ratio, fit_ratio
from spin_chain_state_prep.common import apply_uniformly_controlled_ry_prefix
from spin_chain_state_prep.limbo.alt_prep import OneColorFredkinDepthPrep, OneColorMotzkinDepthPrep
from spin_chain_state_prep.preparation import FredkinAncillaPrep, MotzkinCXPrep, MotzkinDepthPrep


def extrapolate_unoptimized(family: str, site_counts: list[int], output_dir: Path):
    """Measures level-0 circuits without generator pruning, fits both resource ratios of every colored target to the uncolored circuit
    and checks default pruning. Motzkin has two colored targets, the CX-optimized one labelled colored and the depth-optimized one
    labelled colored_depth, while the two Fredkin targets coincide.
    :param family: Walk family, motzkin or fredkin.
    :param site_counts: Ascending chain sizes used for both resource-ratio extrapolations.
    :param output_dir: Directory receiving all measurements, fitting diagnostics and comparison figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{family}_unoptimized_ratios.json"
    metadata = {"qiskit": qiskit_version, "basis_gates": ["cx", "rz", "sx", "x"], "optimization_level": 0, "seed_transpiler": 7,
                "source_pruning_thresholds": {"unpruned": 0, "pruned": 1e-10}}
    data = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {**metadata, "measurements": {"unpruned": {}, "pruned": {}}}
    assert all(data[key] == value for key, value in metadata.items()), "Cached circuits use different decomposition or pruning settings"
    preparation_types = {"motzkin": (OneColorMotzkinDepthPrep, MotzkinCXPrep, MotzkinDepthPrep), "fredkin": (OneColorFredkinDepthPrep, FredkinAncillaPrep)}
    preparations = {label: preparation() for label, preparation in zip(("uncolored", "colored", "colored_depth"), preparation_types[family])}
    check_sites = sorted({site_counts[0], site_counts[-1]})
    for mode, sizes in (("unpruned", site_counts), ("pruned", check_sites)):
        synthesis = partial(apply_uniformly_controlled_ry_prefix, eps=metadata["source_pruning_thresholds"][mode])
        with patch("spin_chain_state_prep.preparation.apply_uniformly_controlled_ry_prefix", synthesis):
            for num_sites in sizes:
                key = str(num_sites)
                if key not in data["measurements"][mode]:
                    data["measurements"][mode][key] = {}
                for label, preparation in preparations.items():
                    if label in data["measurements"][mode][key]:
                        continue
                    circuit = transpile(preparation.prepare(num_sites), basis_gates=metadata["basis_gates"], optimization_level=0, seed_transpiler=7)
                    result = {"cx": circuit.count_ops().get("cx", 0), "depth": circuit.depth()}
                    del circuit
                    data["measurements"][mode][key][label] = result
                    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                    print("{}, N={}, {}: CX={}, depth={}".format(mode, num_sites, label, result["cx"], result["depth"]), flush=True)
    sites = np.array(site_counts)
    coefficients = {"motzkin": {"cx": (3 / 4, 13 / 4, 15 / 4), "depth": (9 / 2, 17 / 2, 9 / 2)}, "fredkin": {"cx": (1 / 8, 5 / 2), "depth": (3 / 4, 2)}}[family]
    colored_labels = list(preparations)[1:]
    references = {label: {metric: values[index] / values[0] for metric, values in coefficients.items()} for index, label in enumerate(colored_labels, 1)}
    data.update(sites=site_counts, pruning_check_sites=check_sites, references=references, fits={},
                nominal_leading_coefficients={metric: dict(zip(preparations, values)) for metric, values in coefficients.items()})
    for index, label in enumerate(colored_labels, 1):
        data["fits"][label] = {}
        suffix, title = ("_depth_target", "\nDepth target, generator pruning disabled") if label == "colored_depth" else ("", "\nGenerator pruning disabled")
        for metric in ("cx", "depth"):
            # The colored target is fitted under the plain colored name, which is the one the ratio drawings read.
            costs = {name: np.array([data["measurements"]["unpruned"][str(size)][source][metric] for size in sites])
                     for name, source in (("uncolored", "uncolored"), ("colored", label))}
            ratios = costs["colored"] / costs["uncolored"]
            fits = {"ratio_model": "1 + (L - 1) / (1 + B log2(N)/N + C/N)", "ratio_fits": [], "count_fits": []}
            for minimum in (40, 64, 96, 128, 160):
                fits["ratio_fits"].append(fit_ratio(sites, ratios, minimum))
                selected = sites >= minimum
                independent = {name: fit_counts(sites[selected], values[selected], True) for name, values in costs.items()}
                limit = independent["colored"]["coefficients"]["a"] / independent["uncolored"]["coefficients"]["a"]
                fits["count_fits"].append({"min_sites": minimum, "fits": independent, "limit": limit})
            fits["upper_size_fits"] = [fit_ratio(sites[sites <= maximum], ratios[sites <= maximum], 40)
                                      for maximum in (160, 224, 320, 384, 512, 640, 768, 1024)]
            data["fits"][label][metric] = fits
            reference_label = "{:g} / {:g}".format(coefficients[metric][index], coefficients[metric][0])
            draw_ratio(sites, ratios, fits["ratio_fits"], references[label][metric], output_dir / f"{family}_{metric}_ratio_unoptimized{suffix}.png",
                       "CX" if metric == "cx" else "depth", 0, reference_label, title, fits["count_fits"], family.capitalize())
            print(json.dumps({"label": label, "metric": metric, "ratio_fits": fits["ratio_fits"],
                              "independent_fit_limits": [fit["limit"] for fit in fits["count_fits"]]}), flush=True)
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["motzkin", "fredkin"], default="motzkin")
    parser.add_argument("--sites", type=int, nargs="+", default=[40, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 288, 320, 352, 384, 512, 640, 768, 1024])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "out")
    arguments = parser.parse_args()
    extrapolate_unoptimized(arguments.family, arguments.sites, arguments.output_dir)
