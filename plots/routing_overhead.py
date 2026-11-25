"""Measures and extrapolates connectivity overhead for the CX-optimized 2-colored Motzkin preparation."""
import json
from argparse import ArgumentParser
from hashlib import sha256
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy import ndarray
from qiskit import __version__ as qiskit_version, transpile
from qiskit.transpiler import CouplingMap

from spin_chain_state_prep.preparation import get_motzkin_circuit


def main():
    """Measures requested chain sizes, caches completed compilations, and compares asymptotic extrapolation models."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, nargs="+", default=[4, 8, 16, 24, 36, 40, 48, 64, 80, 96, 128, 160, 192, 256, 384, 512])
    parser.add_argument("--seed-count", type=int, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--analyze-only", action="store_true")
    mode.add_argument("--measure-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "out" / "routing_overhead.json")
    arguments = parser.parse_args()
    if not arguments.analyze_only:
        measure(arguments.sites, arguments.seed_count, arguments.output)
    if not arguments.measure_only:
        analyze(arguments.output)


def measure(site_counts: list[int], seed_count: int, output: Path) -> dict:
    """Compiles Motzkin circuits on growing grid and heavy-hex patches and caches their optimized CX counts.
    :param site_counts: Chain lengths to measure, each using the current CX-optimized 2-colored preparation.
    :param seed_count: Number of independently seeded SABRE compilations per topology and chain length.
    :param output: JSON file receiving settings and incrementally saved measurements.
    :return: Settings and measurements, including all-to-all counts and individual routing trials."""
    root = Path(__file__).resolve().parents[1]
    sources = [root / "src" / "spin_chain_state_prep" / name for name in ("preparation.py", "common.py")]
    settings = {"qiskit": qiskit_version, "basis_gates": ["cx", "rz", "sx", "x"], "optimization_level": 3, "baseline_seed": 7,
                "layout_method": "sabre", "routing_method": "sabre", "source_sha256": sha256(b"".join(path.read_bytes() for path in sources)).hexdigest()}
    data = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {"settings": settings, "measurements": {}}
    assert data["settings"] == settings, "Cached routing measurements use different code or compiler settings"
    output.parent.mkdir(parents=True, exist_ok=True)
    for num_sites in site_counts:
        key = str(num_sites)
        circuit = get_motzkin_circuit(num_sites, "cx")
        if key not in data["measurements"]:
            baseline = transpile(circuit, basis_gates=settings["basis_gates"], optimization_level=3, seed_transpiler=7)
            data["measurements"][key] = {"logical_qubits": circuit.num_qubits, "baseline_cx": baseline.count_ops().get("cx", 0), "topologies": {}}
        distance = 7
        while (5 * distance ** 2 - 2 * distance - 1) // 2 < circuit.num_qubits:
            distance += 2
        heavy_hex = CouplingMap.from_heavy_hex(distance)
        side = isqrt(heavy_hex.size())
        side += side ** 2 < heavy_hex.size()
        maps = {"grid": CouplingMap.from_grid(side, side), "heavy_hex": heavy_hex}
        for name, coupling in maps.items():
            topologies = data["measurements"][key]["topologies"]
            if name not in topologies:
                topologies[name] = {"physical_qubits": coupling.size(), "grid_side": side if name == "grid" else None,
                                    "heavy_hex_distance": distance if name == "heavy_hex" else None, "trials": {}}
            for seed in range(seed_count):
                if str(seed) in topologies[name]["trials"]:
                    continue
                started = perf_counter()
                routed = transpile(circuit, basis_gates=settings["basis_gates"], coupling_map=coupling, optimization_level=3,
                                   layout_method="sabre", routing_method="sabre", seed_transpiler=seed)
                count = routed.count_ops().get("cx", 0)
                topologies[name]["trials"][str(seed)] = {"cx": count, "seconds": perf_counter() - started}
                output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                factor = count / data["measurements"][key]["baseline_cx"]
                print(f"N={num_sites}, {name}, seed={seed}: CX={count}, factor={factor:.4f}", flush=True)
            counts = [trial["cx"] for trial in topologies[name]["trials"].values()]
            topologies[name].update(min_cx=min(counts), median_cx=np.median(counts).item(), max_cx=max(counts))
            output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def analyze(output: Path):
    """Fits finite-limit and growing models, checks fitting windows and held-out sizes, and saves a comparison figure.
    :param output: JSON cache supplying completed routing measurements and receiving fitted model diagnostics."""
    data = json.loads(output.read_text(encoding="utf-8"))
    sites = np.array(sorted(int(key) for key in data["measurements"]))
    matrices = model_matrices(sites)
    data["fits"] = {}
    data["count_fits"] = []
    for topology in ("grid", "heavy_hex"):
        ratios = np.array([data["measurements"][str(size)]["topologies"][topology]["median_cx"] /
                           data["measurements"][str(size)]["baseline_cx"] for size in sites])
        data["fits"][topology] = []
        for minimum in (16, 36, 64, 128):
            selected = sites >= minimum
            training = selected & (sites <= 256)
            validation = sites > 256
            for model, matrix in matrices.items():
                coefficients = np.linalg.lstsq(matrix[selected], ratios[selected], rcond=None)[0]
                residuals = matrix[selected] @ coefficients - ratios[selected]
                trained = np.linalg.lstsq(matrix[training], ratios[training], rcond=None)[0]
                held_out = matrix[validation] @ trained - ratios[validation]
                limit = None if model.endswith("growth") else coefficients[0].item()
                fit = {"model": model, "min_sites": minimum, "max_sites": sites[-1].item(), "limit": limit, "coefficients": coefficients.tolist()}
                fit.update(rmse=np.sqrt(np.mean(residuals ** 2)).item(), holdout_rmse=np.sqrt(np.mean(held_out ** 2)).item())
                data["fits"][topology].append(fit)
    for minimum in (36, 64, 128):
        selected = sites >= minimum
        matrix = np.column_stack([sites[selected] ** 2, sites[selected] * np.log2(sites[selected]), sites[selected]])
        scale = np.max(np.abs(matrix), axis=0)
        counts = {"baseline": np.array([data["measurements"][str(size)]["baseline_cx"] for size in sites[selected]])}
        for topology in ("grid", "heavy_hex"):
            counts[topology] = np.array([data["measurements"][str(size)]["topologies"][topology]["median_cx"] for size in sites[selected]])
        coefficients = {name: (np.linalg.lstsq(matrix / scale, values, rcond=None)[0] / scale).tolist() for name, values in counts.items()}
        limits = {name: coefficients[name][0] / coefficients["baseline"][0] for name in ("grid", "heavy_hex")}
        data["count_fits"].append({"min_sites": minimum, "coefficients": coefficients, "limits": limits})
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    draw(data, sites, output.with_suffix(".png"))
    print(json.dumps(data["fits"], indent=2), flush=True)
    print(json.dumps(data["count_fits"], indent=2), flush=True)


def model_matrices(sites: ndarray) -> dict[str, ndarray]:
    """Builds linear design matrices for three finite-limit corrections and two unbounded-growth alternatives.
    :param sites: Positive chain lengths at which the candidate routing-overhead models are evaluated.
    :return: Design matrices whose first column is a constant and remaining columns are finite-size or growing terms."""
    ones = np.ones_like(sites)
    matrices = {"inverse_sqrt": np.column_stack([ones, 1 / np.sqrt(sites)]), "log_over_n": np.column_stack([ones, np.log2(sites) / sites])}
    matrices.update(log_and_inverse_n=np.column_stack([ones, np.log2(sites) / sites, 1 / sites]),
                    log_growth=np.column_stack([ones, np.log2(sites)]), sqrt_growth=np.column_stack([ones, np.sqrt(sites)]))
    return matrices


def draw(data: dict, sites: ndarray, output: Path):
    """Plots measured routing ratios and the extrapolated finite limits with model and fit-window sensitivity.
    :param data: Routing measurements and fitted model diagnostics for both topologies.
    :param sites: Increasing chain lengths present in the completed measurement cache.
    :param output: PNG file receiving the standalone scientific figure."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from scipy.special import xlogy
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    smooth = np.geomspace(128, sites[-1] * 2, 500)
    inverse = np.linspace(0, 1 / np.sqrt(128), 500)
    finite_matrices = {"inverse_sqrt": np.column_stack([np.ones_like(inverse), inverse]),
                       "log_over_n": np.column_stack([np.ones_like(inverse), -2 * xlogy(inverse ** 2, inverse) / np.log(2)])}
    finite_matrices["log_and_inverse_n"] = np.column_stack([finite_matrices["log_over_n"], inverse ** 2])
    for topology, color in (("grid", "tab:blue"), ("heavy_hex", "tab:orange")):
        ratios = np.array([data["measurements"][str(size)]["topologies"][topology]["median_cx"] /
                           data["measurements"][str(size)]["baseline_cx"] for size in sites])
        trials = [[trial["cx"] / data["measurements"][str(size)]["baseline_cx"] for trial in
                   data["measurements"][str(size)]["topologies"][topology]["trials"].values()] for size in sites]
        spread = np.array([[value - min(values), max(values) - value] for value, values in zip(ratios, trials)]).T
        axes[0].errorbar(sites, ratios, yerr=spread, color=color, marker="o", linestyle="none", label=topology.replace("_", " "))
        selected = sites >= 64
        axes[1].errorbar(1 / np.sqrt(sites[selected]), ratios[selected], yerr=spread[:, selected], color=color, marker="o", linestyle="none")
        predictions = []
        for fit in data["fits"][topology]:
            if fit["model"].endswith("growth"):
                continue
            predicted = finite_matrices[fit["model"]] @ fit["coefficients"]
            if fit["min_sites"] >= 64:
                predictions.append(predicted)
            if fit["min_sites"] == 128:
                axes[0].plot(smooth, model_matrices(smooth)[fit["model"]] @ fit["coefficients"], color=color, alpha=0.6)
                axes[1].plot(inverse, predicted, color=color, alpha=0.6)
                axes[1].plot(0, fit["limit"], marker="D", color=color, markersize=5)
        envelope = np.array(predictions)
        selected = inverse <= 1 / np.sqrt(128)
        axes[1].fill_between(inverse[selected], envelope.min(axis=0)[selected], envelope.max(axis=0)[selected], color=color, alpha=0.15)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("Number of sites N")
    axes[0].set_ylabel("Routed CX count / all-to-all CX count")
    axes[0].set_title("Seed medians; bars show seed ranges")
    axes[0].legend()
    axes[1].set_xlabel("1 / sqrt(N); zero is infinite N")
    axes[1].set_title("Finite-limit models; shading shows model/window spread")
    axes[1].set_xlim(-0.005, 1 / np.sqrt(64) + 0.005)
    for axis in axes:
        axis.grid(alpha=0.3)
    figure.suptitle("2-colored Motzkin routing overhead: growing square-grid and heavy-hex patches")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
