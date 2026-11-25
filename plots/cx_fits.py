"""Fits every displayed level-3 CX point through forty sites for three SG states per walk family."""

import json
from argparse import ArgumentParser
from fractions import Fraction
from pathlib import Path

import matplotlib
import numpy as np
from numpy import ndarray
from qiskit import __version__ as qiskit_version, transpile

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from spin_chain_state_prep.limbo.alt_prep import OneColorFredkinDepthPrep, OneColorMotzkinDepthPrep
from spin_chain_state_prep.limbo.weighted import WeightedFredkinPrep, WeightedMotzkinCXPrep
from spin_chain_state_prep.preparation import FredkinAncillaPrep, MotzkinCXPrep


def run_fits(output_dir: Path):
    """Reuses measured counts, fills missing points through forty sites, and fits all six displayed SG curves.
    :param output_dir: Directory receiving the measured counts, fit parameters and comparison figure."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "cx_fits.json"
    preparations = {"motzkin_1": OneColorMotzkinDepthPrep(), "motzkin_2": MotzkinCXPrep(), "motzkin_weighted": WeightedMotzkinCXPrep(Fraction(2)),
                    "fredkin_1": OneColorFredkinDepthPrep(), "fredkin_2": FredkinAncillaPrep(), "fredkin_weighted": WeightedFredkinPrep(Fraction(2))}
    metadata = {"qiskit": qiskit_version, "basis_gates": ["cx", "rz", "sx", "x"], "optimization_level": 3, "seed_transpiler": 7, "area_weight": 2}
    data = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {**metadata, "measurements": {name: {} for name in preparations}}
    assert all(data[key] == value for key, value in metadata.items()), "Cached counts use different transpilation settings"
    site_counts = {"motzkin": list(range(1, 41)), "fredkin": list(range(2, 41, 2))}
    data.update(fit_sites=site_counts, primary_model="quadratic_log", fits={})
    for name, preparation in preparations.items():
        for num_sites in site_counts[name.split("_")[0]]:
            if str(num_sites) in data["measurements"][name]:
                continue
            circuit = transpile(preparation.prepare(num_sites), basis_gates=data["basis_gates"], optimization_level=3, seed_transpiler=7)
            count = circuit.count_ops().get("cx", 0)
            data["measurements"][name][str(num_sites)] = count
            output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            print(f"{name}: N={num_sites}, CX={count}", flush=True)
    for name in preparations:
        sites = np.array(site_counts[name.split("_")[0]])
        counts = np.array([data["measurements"][name][str(size)] for size in sites])
        data["fits"][name] = {}
        for model, logarithmic in (("quadratic", False), ("quadratic_log", True)):
            fit = fit_counts(sites, counts, logarithmic)
            fit.update(min_sites=sites[0].item(), max_sites=sites[-1].item(), samples=len(sites))
            data["fits"][name][model] = fit
        print(name + ": " + json.dumps(data["fits"][name]["quadratic_log"]), flush=True)
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    draw_fits(data["measurements"], data["fits"], site_counts, output_dir / "cx_fits.png")


def fit_counts(sites: ndarray[int], counts: ndarray[int], logarithmic: bool) -> dict[str, object]:
    """Fits raw CX counts by ordinary least squares with scaled columns and returns parameters and residual errors.
    :param sites: Chain sizes included in the fit.
    :param counts: Level-3 CX counts at those sizes.
    :param logarithmic: Whether to add an N log2(N) term to the quadratic model.
    :return: Model coefficients, RMS and maximum absolute CX residuals, normalized RMS residual and coefficient of determination."""
    columns = [sites ** 2]
    if logarithmic:
        columns.append(sites * np.log2(sites))
    columns.append(sites)
    matrix = np.column_stack(columns)
    scale = np.max(np.abs(matrix), axis=0)
    coefficients = np.linalg.lstsq(matrix / scale, counts, rcond=None)[0] / scale
    residuals = matrix @ coefficients - counts
    rmse = np.sqrt(np.mean(residuals ** 2))
    return {"coefficients": dict(zip("abc", coefficients.tolist())), "rmse": rmse, "max_absolute_error": np.max(np.abs(residuals)),
            "normalized_rmse": rmse / np.ptp(counts), "r2": 1 - np.sum(residuals ** 2) / np.sum((counts - np.mean(counts)) ** 2)}


def draw_fits(measurements: dict[str, dict[str, int]], fits: dict[str, dict[str, dict[str, object]]], site_counts: dict[str, list[int]], output: Path):
    """Plots all displayed CX points and three-term fits, with absolute residuals including zero-count points.
    :param measurements: Measured counts keyed by state and chain size.
    :param fits: Fitting results keyed by state and model.
    :param site_counts: Every displayed chain size by walk family.
    :param output: PNG file receiving the comparison figure."""
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex="col", gridspec_kw={"height_ratios": [3, 1]})
    for column, family in enumerate(("motzkin", "fredkin")):
        sites = np.array(site_counts[family])
        smooth = np.linspace(sites[0], sites[-1], 1000)
        for variant, label, color in (("1", "uncolored", "red"), ("2", "2-colored", "green"), ("weighted", "area-weighted", "blue")):
            name = f"{family}_{variant}"
            coefficients = fits[name]["quadratic_log"]["coefficients"]
            a, b, c = (coefficients[key] for key in "abc")
            measured = np.array([measurements[name][str(size)] for size in sites])
            predicted = a * sites ** 2 + b * sites * np.log2(sites) + c * sites
            axes[0, column].plot(sites, measured, color=color, marker="o", linestyle="none", label=label)
            axes[0, column].plot(smooth, a * smooth ** 2 + b * smooth * np.log2(smooth) + c * smooth, color=color, linestyle="--")
            axes[1, column].plot(sites, predicted - measured, color=color, marker="o", label=label)
        axes[0, column].set_title(f"{family.capitalize()}: level 3, all points N={sites[0]}–{sites[-1]}")
        axes[0, column].set_ylabel("CX count")
        axes[0, column].legend()
        axes[1, column].set_xlabel("Number of sites N")
        axes[1, column].set_ylabel("Fit residual (CX gates)")
        axes[1, column].axhline(0, color="black", linewidth=0.8)
        for row in range(2):
            axes[row, column].grid(alpha=0.3)
    figure.suptitle("CX counts and fits: aN² + bN log₂N + cN (points: measured; dashed: fit)")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "out")
    arguments = parser.parse_args()
    run_fits(arguments.output_dir)
