"""Measures and extrapolates the level-3 CX-count ratio of uniform 2-colored and uncolored Motzkin SG circuits."""

import json
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
import numpy as np
from numpy import ndarray
from qiskit import __version__ as qiskit_version, transpile
from scipy.optimize import curve_fit
from scipy.special import xlogy

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from spin_chain_state_prep.limbo.alt_prep import OneColorMotzkinDepthPrep
from spin_chain_state_prep.preparation import MotzkinCXPrep


def extrapolate_ratio(site_counts: list[int], source: Path, output_dir: Path):
    """Reuses CX counts, measures missing sizes, and saves a freely fitted ratio limit and range checks.
    :param site_counts: Chain sizes to use for the asymptotic comparison.
    :param source: Existing level-3 CX-count cache supplying measured Motzkin values.
    :param output_dir: Directory receiving the ratio measurements, fit parameters and figure."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cached = json.loads(source.read_text(encoding="utf-8"))
    metadata = {"qiskit": qiskit_version, "basis_gates": ["cx", "rz", "sx", "x"], "optimization_level": 3, "seed_transpiler": 7}
    assert all(cached[key] == value for key, value in metadata.items()), "Cached counts use different transpilation settings"
    output = output_dir / "motzkin_cx_ratio.json"
    data = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {**metadata, "measurements": {}}
    assert all(data[key] == value for key, value in metadata.items()), "Ratio cache uses different transpilation settings"
    preparations = {"uncolored": OneColorMotzkinDepthPrep(), "colored": MotzkinCXPrep()}
    for num_sites in site_counts:
        key = str(num_sites)
        if key not in data["measurements"]:
            data["measurements"][key] = {}
        for label, preparation in preparations.items():
            if label in data["measurements"][key]:
                continue
            previous = cached["measurements"]["motzkin_1" if label == "uncolored" else "motzkin_2"]
            if key in previous:
                data["measurements"][key][label] = previous[key]
            else:
                circuit = transpile(preparation.prepare(num_sites), basis_gates=metadata["basis_gates"], optimization_level=3, seed_transpiler=7)
                data["measurements"][key][label] = circuit.count_ops().get("cx", 0)
                print("N={}, {}: CX={}".format(num_sites, label, data["measurements"][key][label]), flush=True)
            output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    sites = np.array(site_counts)
    counts = {label: np.array([data["measurements"][str(size)][label] for size in sites]) for label in preparations}
    ratios = counts["colored"] / counts["uncolored"]
    data.update(sites=site_counts, reference_ratio=3.25 / 0.75, ratio_fits=[fit_ratio(sites, ratios, minimum) for minimum in (40, 64, 96, 128, 160)])
    data["ratio_model"] = "1 + (L - 1) / (1 + B log2(N)/N + C/N)"
    data["upper_size_fits"] = [fit_ratio(sites[sites <= maximum], ratios[sites <= maximum], 40) for maximum in (160, 224, 320, 384, 512, 640, 768, 1024)]
    data["count_fits"] = []
    for minimum in (40, 64, 96, 128, 160):
        selected = sites >= minimum
        matrix = np.column_stack([sites[selected] ** 2, sites[selected] * np.log2(sites[selected]), sites[selected]])
        scale = np.max(np.abs(matrix), axis=0)
        coefficients = {label: (np.linalg.lstsq(matrix / scale, values[selected], rcond=None)[0] / scale).tolist() for label, values in counts.items()}
        data["count_fits"].append({"min_sites": minimum, "coefficients": coefficients, "limit": coefficients["colored"][0] / coefficients["uncolored"][0]})
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    draw_ratio(sites, ratios, data["ratio_fits"], data["reference_ratio"], output_dir / "motzkin_cx_ratio.png")
    print(json.dumps({"ratio_fits": data["ratio_fits"], "count_fit_limits": [fit["limit"] for fit in data["count_fits"]]}), flush=True)


def fit_ratio(sites: ndarray[int], ratios: ndarray[float], minimum: int) -> dict[str, object]:
    """Fits a logarithmic finite-size correction directly to measured resource ratios without fixing the limit.
    :param sites: Chain sizes supplying measured ratios.
    :param ratios: Ratios of colored to uncolored resource costs.
    :param minimum: Smallest size retained in this fitting window.
    :return: Free limit and correction parameters, fitting bounds, sample count and residual errors."""
    selected = sites >= minimum
    parameters, _ = curve_fit(ratio_model, 1 / sites[selected], ratios[selected], p0=[ratios[-1] + 1 / 2, 10, -10], maxfev=10000)
    residuals = ratio_model(1 / sites[selected], *parameters) - ratios[selected]
    return {"min_sites": minimum, "max_sites": sites[-1].item(), "samples": np.count_nonzero(selected), "parameters": parameters.tolist(),
            "limit": parameters[0], "rmse": np.sqrt(np.mean(residuals ** 2)), "max_absolute_error": np.max(np.abs(residuals))}


def ratio_model(inverse_sites: ndarray[float], limit: float, logarithmic: float, linear: float) -> ndarray[float]:
    """Evaluates a ratio with logarithmic finite-size corrections and its continuous extension at inverse size zero.
    :param inverse_sites: Reciprocal chain sizes, including zero for infinite size.
    :param limit: Freely fitted infinite-size ratio.
    :param logarithmic: Coefficient of log2(N)/N in the correction denominator.
    :param linear: Coefficient of 1/N in the correction denominator.
    :return: Ratio values, with the value at inverse size zero equal to the fitted limit."""
    return 1 + (limit - 1) / (1 - logarithmic * xlogy(inverse_sites, inverse_sites) / np.log(2) + linear * inverse_sites)


def draw_ratio(sites: ndarray[int], ratios: ndarray[float], fits: list[dict[str, object]], reference: float, output: Path, metric: str = "CX",
               optimization_level: int = 3, reference_label: str = "3.25 / 0.75", title_suffix: str = "", count_fits: list[dict[str, object]] | None = None,
               family: str = "Motzkin"):
    """Plots measured resource ratios and the extrapolation to inverse size zero, with fitting-range sensitivity.
    :param sites: Chain sizes supplying measured ratios.
    :param ratios: Ratios of colored to uncolored resource costs.
    :param fits: Direct ratio fits with different lower size cutoffs.
    :param reference: Comparison value that does not constrain the freely fitted limit.
    :param output: PNG file receiving the comparison figure.
    :param metric: Resource label, CX or depth.
    :param optimization_level: Qiskit optimization level used for the plotted measurements.
    :param reference_label: Description of the horizontal comparison value.
    :param title_suffix: Additional description of the circuit construction appended to the figure title.
    :param count_fits: Independent fits of both resource costs to overlay as a second extrapolation, if supplied.
    :param family: Walk-family name displayed in the figure title."""
    figure, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    smooth_sites = np.linspace(sites[0], sites[-1], 1000)
    inverse_sites = np.linspace(0, 1 / sites[0], 1000)
    primary = fits[0]
    axes[0].plot(sites, ratios, color="tab:blue", marker="o", linestyle="none", label=f"Measured {metric} ratio")
    axes[0].plot(smooth_sites, ratio_model(1 / smooth_sites, *primary["parameters"]), color="tab:orange", label="Free-limit fit")
    axes[0].set_xlabel("Number of sites N")
    axes[0].set_ylabel("{}: 2-colored / uncolored".format({"CX": "CX count", "depth": "Depth"}[metric]))
    axes[0].set_title("Measured ratios and fitted finite-size correction")
    lower = np.min([ratio_model(inverse_sites, *fit["parameters"]) for fit in fits], axis=0)
    upper = np.max([ratio_model(inverse_sites, *fit["parameters"]) for fit in fits], axis=0)
    limits = [fit["limit"] for fit in fits]
    shaded = inverse_sites <= 1 / max(fit["min_sites"] for fit in fits)
    axes[1].fill_between(inverse_sites[shaded], lower[shaded], upper[shaded], color="tab:orange", alpha=0.2,
                         label="Fit-window limits: {:.3f}–{:.3f}".format(min(limits), max(limits)))
    axes[1].plot(1 / sites, ratios, color="tab:blue", marker="o", linestyle="none")
    axes[1].plot(inverse_sites, ratio_model(inverse_sites, *primary["parameters"]), color="tab:orange")
    axes[1].plot(0, primary["limit"], color="tab:orange", marker="D", markersize=8, label="Extrapolated limit: {:.4f}".format(primary["limit"]))
    axes[1].set_xlabel("1/N (0 means infinite N)")
    axes[1].set_title("Extrapolation to infinite N")
    axes[1].set_xlim(left=-0.001)
    if count_fits is not None:
        label = "Independent cost fits: limit {:.4f}".format(count_fits[0]["limit"])
        axes[0].plot(smooth_sites, count_ratio_model(1 / smooth_sites, count_fits[0]["fits"]), color="tab:green", label=label)
        axes[1].plot(inverse_sites, count_ratio_model(inverse_sites, count_fits[0]["fits"]), color="tab:green")
        axes[1].plot(0, count_fits[0]["limit"], color="tab:green", marker="s", markersize=7, zorder=4)
    for axis in axes:
        axis.axhline(reference, color="black", linestyle="--", linewidth=1.2, label=f"{reference_label} = {reference:.4f}")
        axis.grid(alpha=0.3)
    legend = {label: handle for axis in axes for handle, label in zip(*axis.get_legend_handles_labels())}
    figure.legend(legend.values(), legend.keys(), loc="lower center", ncol=3, fontsize=9)
    figure.suptitle(f"{family} {metric} ratio: basis CX/RZ/SX/X, optimization level {optimization_level}, seed 7" + title_suffix)
    figure.tight_layout(rect=(0, 0.12, 1, 1))
    figure.savefig(output, dpi=200)
    plt.close(figure)


def count_ratio_model(inverse_sites: ndarray[float], fits: dict[str, dict[str, object]]) -> ndarray[float]:
    """Evaluates the ratio of independent quadratic-logarithmic cost fits continuously through infinite size.
    :param inverse_sites: Reciprocal chain sizes, including zero for infinite size.
    :param fits: Fits of uncolored and colored costs with coefficient keys a, b and c.
    :return: Colored cost divided by uncolored cost, with the value at zero equal to the ratio of leading coefficients."""
    matrix = np.column_stack([np.ones_like(inverse_sites), -xlogy(inverse_sites, inverse_sites) / np.log(2), inverse_sites])
    predicted = {label: matrix @ np.array([fit["coefficients"][key] for key in "abc"]) for label, fit in fits.items()}
    return predicted["colored"] / predicted["uncolored"]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, nargs="+", default=[40, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 288, 320, 352, 384, 512, 640, 768, 1024])
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent / "out" / "cx_fits.json")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "out")
    arguments = parser.parse_args()
    extrapolate_ratio(arguments.sites, arguments.source, arguments.output_dir)
