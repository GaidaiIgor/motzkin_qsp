"""Explores mirror preparations at fixed chain length using identical transpilation settings."""
import csv
import json
from math import asin, sqrt
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, __version__ as qiskit_version, transpile
from qiskit.circuit.library import Isometry, StatePreparation
from scipy.linalg import null_space

from spin_chain_state_prep.common import apply_uniformly_controlled_ry_prefix, controlled_counter_step
from spin_chain_state_prep.limbo.alt_prep import OneColorFredkinDepthPrep, OneColorMotzkinDepthPrep
from spin_chain_state_prep.limbo.mirror import OneColorFredkinMirrorPrep, OneColorMotzkinMirrorPrep, get_mirror_prep


def compare_candidates():
    """Measures every implemented candidate at N=40 and saves its CX count, depth, qubit count and compiler settings."""
    output_dir = Path(__file__).resolve().parent / "out"
    output_dir.mkdir(exist_ok=True)
    settings = {"basis_gates": ["cx", "rz", "sx", "x"], "optimization_level": 3, "seed_transpiler": 7}
    metadata = {"qiskit_version": qiskit_version, "sites": 40, "transpile": settings, "coupling_map": None, "depth": "all gates"}
    (output_dir / "mirror_candidates.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "mirror_candidates.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["family", "candidate", "cx", "depth", "qubits"])
        for family in ("motzkin", "fredkin"):
            amplified = OneColorMotzkinMirrorPrep() if family == "motzkin" else OneColorFredkinMirrorPrep()
            candidates = [("SG", get_mirror_prep(family, True).prepare(40)), ("amplification", amplified.prepare(40))]
            candidates += [("reverse toward first", reverse_mirror(family, 40)), ("reverse away first", reverse_mirror(family, 40, away_first=True))]
            if family == "motzkin":
                candidates.append(("reverse activity", reverse_mirror(family, 40, activity_encoding=True)))
            candidates += [(f"MPS block {block}", mps_mirror(family, 40, block)) for block in (1, 2)]
            for name, candidate in candidates:
                result = transpile(candidate, **settings)
                row = [family, name, result.count_ops().get("cx", 0), result.depth(), result.num_qubits]
                writer.writerow(row)
                print(*row, flush=True)


def reverse_mirror(family: str, num_sites: int, away_first: bool = False, activity_encoding: bool = False) -> QuantumCircuit:
    """Prepares the midpoint height, consumes it while writing the left half backward, then copies its reflection.
    :param family: Motzkin or Fredkin walk family.
    :param num_sites: Even number of physical sites.
    :param away_first: Whether to reuse the original branch rotations with reversed physical step labels.
    :param activity_encoding: Whether to hold Motzkin steps as an activity bit and an up flag until after the counter update.
    :return: Exact mirror circuit borrowing its counter and carries from the future right half."""
    preparation = get_mirror_prep(family, sequential=True)
    half = num_sites // 2
    counts = (OneColorMotzkinDepthPrep if preparation.has_flat_step else OneColorFredkinDepthPrep).build_completion_counts(num_sites)
    circuit = QuantumCircuit(preparation.layout_class.qubits_per_site * num_sites)
    width = preparation.layout_class.get_counter_size(half)
    counter = list(range(preparation.layout_class.qubits_per_site * half, preparation.layout_class.qubits_per_site * half + width))
    carries = list(range(counter[-1] + 1, counter[-1] + width)) if width >= 3 else []
    heights = range(half + 1) if preparation.has_flat_step else range(half % 2, half + 1, 2)
    amplitudes = np.zeros(2 ** width)
    amplitudes[:len(heights)] = np.sqrt(np.array([counts[half][height] for height in heights]) / sum(counts[half][height] for height in heights))
    if width:
        circuit.append(StatePreparation(amplitudes), counter)
    for remaining in range(half, 0, -1):
        active_counter = counter[:preparation.layout_class.get_counter_size(remaining)]
        site = preparation.layout_class.qubits_per_site * (remaining - 1)
        if away_first:
            layout = preparation.layout_class(2 * remaining, remaining, [site + 1, site, site] if preparation.has_flat_step else [site, site],
                                              [], active_counter, carries)
            walk = OneColorMotzkinDepthPrep() if preparation.has_flat_step else OneColorFredkinDepthPrep()
            walk.prepare_directions(circuit, counts, layout)
            walk.update_height(circuit, layout)
            if not preparation.has_flat_step:
                circuit.x(site)
            continue
        heights = range(remaining + 1) if preparation.has_flat_step else range(remaining % 2, remaining + 1, 2)
        if activity_encoding:
            ups = np.array([counts[remaining - 1][height - 1] if height else 0 for height in heights])
            moving = ups + [counts[remaining - 1][height + 1] for height in heights]
            angles = 2 * np.arcsin(np.sqrt(moving / [counts[remaining][height] for height in heights]))
            apply_uniformly_controlled_ry_prefix(circuit, angles, active_counter, site + 1)
            angles = np.arcsin(np.sqrt(np.divide(ups, moving, out=np.zeros(len(heights)), where=moving != 0)))
            apply_uniformly_controlled_ry_prefix(circuit, angles, active_counter, site)
            circuit.cx(site + 1, site)
            apply_uniformly_controlled_ry_prefix(circuit, -angles, active_counter, site)
            circuit.cx(site + 1, site)
            for qubit in active_counter:
                circuit.cx(site, qubit)
            controlled_counter_step(circuit, site + 1, active_counter, carries)
            for qubit in active_counter:
                circuit.cx(site, qubit)
            circuit.cx(site, site + 1)
            continue
        angles = np.array([2 * asin(sqrt(counts[remaining - 1][height - 1] / counts[remaining][height])) if height else 0 for height in heights])
        apply_uniformly_controlled_ry_prefix(circuit, angles, active_counter, site)
        if preparation.has_flat_step:
            weights = np.array([counts[remaining - 1][height + 1] for height in heights])
            totals = weights + [counts[remaining - 1][height] for height in heights]
            angles = np.arcsin(np.sqrt(np.divide(weights, totals, out=np.zeros(len(heights)), where=totals != 0)))
            apply_uniformly_controlled_ry_prefix(circuit, angles, active_counter, site + 1)
            circuit.cx(site, site + 1)
            apply_uniformly_controlled_ry_prefix(circuit, angles, active_counter, site + 1)
            circuit.cx(site, site + 1)
        layout = preparation.layout_class(num_sites, remaining - 1, [site, site + 1, site + 1] if preparation.has_flat_step else [site, site],
                                          [], active_counter, carries)
        update = QuantumCircuit(circuit.num_qubits)
        preparation.update_height(update, layout)
        circuit.compose(update.inverse(), inplace=True)
    for site in range(half):
        preparation.copy_mirrored_step(circuit, preparation.layout_class.at(num_sites, num_sites - 1 - site).site_qubits,
                                       preparation.layout_class.at(num_sites, site).site_qubits)
    return circuit


def mps_mirror(family: str, num_sites: int, block_size: int = 1) -> QuantumCircuit:
    """Canonicalizes the height MPS and synthesizes its one-site or blocked isometries with Qiskit.
    :param family: Motzkin or Fredkin walk family.
    :param num_sites: Even number of physical sites.
    :param block_size: Number of left-half sites consumed by each isometry.
    :return: Mirror circuit with its MPS bond register borrowed from the right half."""
    preparation = get_mirror_prep(family, sequential=True)
    half, site_width = num_sites // 2, preparation.layout_class.qubits_per_site
    cores = []
    for site in range(half):
        heights = range(site + 1) if preparation.has_flat_step else range(site % 2, site + 1, 2)
        next_count = site + 2 if preparation.has_flat_step else (site + 1) // 2 + 1
        core = np.zeros((len(heights), 2 ** site_width, next_count if site < half - 1 else 1))
        for index, height in enumerate(heights):
            for symbol, step in ((0, 0), (1, 1), (2, -1)) if preparation.has_flat_step else ((0, -1), (1, 1)):
                if height + step >= 0:
                    core[index, symbol, (height + step) >> preparation.layout_class.height_shift if site < half - 1 else 0] = 1
        cores.append(core)
    blocks = []
    for start in range(0, half, block_size):
        core = cores[start]
        for next_core in cores[start + 1:start + block_size]:
            core = np.einsum("asb,btc->atsc", core, next_core).reshape(core.shape[0], core.shape[1] * next_core.shape[1], next_core.shape[2])
        blocks.append(core)
    for index in range(len(blocks) - 1, 0, -1):
        left, values, right = np.linalg.svd(blocks[index].reshape(blocks[index].shape[0], -1), full_matrices=False)
        rank = np.count_nonzero(values > 1e-13 * values[0])
        blocks[index] = right[:rank].reshape(rank, blocks[index].shape[1], blocks[index].shape[2])
        blocks[index - 1] = np.einsum("asb,bc->asc", blocks[index - 1], left[:, :rank] * values[:rank])
    blocks[0] /= np.linalg.norm(blocks[0])
    circuit = QuantumCircuit(site_width * num_sites)
    counter = list(range(site_width * half, site_width * half + max((core.shape[0] - 1).bit_length() for core in blocks)))
    prepared = 0
    for core in blocks:
        old_width, new_width = (core.shape[0] - 1).bit_length(), (core.shape[2] - 1).bit_length()
        physical_width = (core.shape[1] - 1).bit_length()
        matrix = np.zeros((2 ** (new_width + physical_width), 2 ** old_width), dtype=complex)
        for symbol in range(core.shape[1]):
            matrix[symbol * 2 ** new_width:symbol * 2 ** new_width + core.shape[2], :core.shape[0]] = core[:, symbol, :].T
        if core.shape[0] < 2 ** old_width:
            matrix[:, core.shape[0]:] = null_space(matrix[:, :core.shape[0]].conj().T)[:, :2 ** old_width - core.shape[0]]
        sites = list(range(prepared, prepared + physical_width))
        qubits = counter[:old_width] + counter[old_width:new_width] + sites[max(0, old_width - new_width):]
        circuit.append(Isometry(matrix, 0, 0, epsilon=1e-13), qubits)
        for bit in range(old_width - new_width):
            circuit.cx(counter[new_width + bit], sites[bit])
            circuit.cx(sites[bit], counter[new_width + bit])
        prepared += physical_width
    for site in range(half):
        preparation.copy_mirrored_step(circuit, preparation.layout_class.at(num_sites, num_sites - 1 - site).site_qubits,
                                       preparation.layout_class.at(num_sites, site).site_qubits)
    return circuit


if __name__ == "__main__":
    compare_candidates()
