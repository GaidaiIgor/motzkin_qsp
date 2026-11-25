"""Measures and plots SG versus non-SG mirror resources through forty sites with identical transpilation settings."""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qiskit import __version__ as qiskit_version, transpile

from spin_chain_state_prep.limbo.mirror import get_mirror_prep


def compare_mirrors():
    """Saves exact transpiled CX counts, total circuit depths, qubit counts and a comparison figure for both families."""
    output_dir = Path(__file__).resolve().parent / "out"
    output_dir.mkdir(exist_ok=True)
    settings = {"basis_gates": ["cx", "rz", "sx", "x"], "optimization_level": 3, "seed_transpiler": 7}
    metadata = {"qiskit_version": qiskit_version, "transpile": settings, "coupling_map": None,
                "depth_definition": "QuantumCircuit.depth(): all gates, not CX-only depth", "num_sites": list(range(2, 41, 2))}
    metadata["non_sg_implementation"] = "reverse midpoint preparation, CX target"
    (output_dir / "mirror_comparison.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    rows = []
    with (output_dir / "mirror_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["family", "sites", "approach", "cx", "depth", "qubits"], lineterminator="\n")
        writer.writeheader()
        for family in ("motzkin", "fredkin"):
            for sites in range(2, 41, 2):
                for sequential in (True, False):
                    circuit = transpile(get_mirror_prep(family, sequential).prepare(sites), **settings)
                    row = {"family": family, "sites": sites, "approach": "SG" if sequential else "non-SG",
                           "cx": circuit.count_ops().get("cx", 0), "depth": circuit.depth(), "qubits": circuit.num_qubits}
                    rows.append(row)
                    writer.writerow(row)
                file.flush()
                print("{} N={}: SG {}/{}, non-SG {}/{}".format(family, sites, rows[-2]["cx"], rows[-2]["depth"],
                                                            rows[-1]["cx"], rows[-1]["depth"]), flush=True)
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for column, family in enumerate(("motzkin", "fredkin")):
        for axis_row, stat in enumerate(("cx", "depth")):
            for approach, color, marker in (("SG", "tab:blue", "o"), ("non-SG", "tab:orange", "s")):
                values = [row for row in rows if row["family"] == family and row["approach"] == approach]
                axes[axis_row, column].plot([row["sites"] for row in values], [row[stat] for row in values], color=color, marker=marker, label=approach)
            axes[axis_row, column].set_ylabel("CX count" if stat == "cx" else "Total circuit depth")
            axes[axis_row, column].set_ylim(bottom=0)
            axes[axis_row, column].grid(alpha=0.25)
            axes[axis_row, column].legend()
        axes[0, column].set_title(family.capitalize())
        axes[1, column].set_xlabel("Number of sites N")
        axes[1, column].set_xticks(range(2, 41, 4))
    figure.suptitle("Regular mirror states: SG versus reverse generation (CX target)\nCX/RZ/SX/X basis, optimization level 3, seed 7")
    figure.tight_layout()
    figure.savefig(output_dir / "mirror_comparison.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    compare_mirrors()
