"""Verifies analytical CX counts for uniform uncolored and 2-colored SG preparations."""

import json
from argparse import ArgumentParser
from functools import cache
from math import comb
from pathlib import Path

import numpy as np
from numpy import ndarray
from qiskit import __version__ as qiskit_version, transpile

from spin_chain_state_prep.common import apply_uniformly_controlled_ry_prefix, prefix_multiplexor_cx_cost, walsh_hadamard_transform
from spin_chain_state_prep.limbo.alt_prep import OneColorFredkinDepthPrep, OneColorMotzkinDepthPrep
from spin_chain_state_prep.preparation import FredkinAncillaPrep, MotzkinCXPrep


def verify_counts(max_sites: int, large_sites: list[int], output: Path):
    """Checks exact counting formulas against decomposition and records level-3 counts separately.
    :param max_sites: Largest site count in the consecutive verification range.
    :param large_sites: Additional site counts to verify beyond that range.
    :param output: JSON file receiving all numerical comparisons."""
    preparations = {"motzkin_1": OneColorMotzkinDepthPrep, "motzkin_2": MotzkinCXPrep,
                    "fredkin_1": OneColorFredkinDepthPrep, "fredkin_2": FredkinAncillaPrep}
    results = []
    for num_sites in sorted(set(range(1, max_sites + 1)) | set(large_sites)):
        for state, preparation in preparations.items():
            family, colors = state.split("_")
            if family == "fredkin" and num_sites % 2:
                continue
            predicted = analytical_count(family, int(colors), num_sites)
            circuit = preparation().prepare(num_sites)
            decomposed = transpile(circuit, basis_gates=["cx", "rz", "sx", "x"], optimization_level=0)
            actual = decomposed.count_ops().get("cx", 0)
            assert predicted["total"] == actual, (state, num_sites, predicted, actual)
            result = {"state": state, "sites": num_sites, **predicted, "decomposed": actual}
            if num_sites in {2, 4, 8, 16, 32, 40, *large_sites}:
                optimized = transpile(circuit, basis_gates=["cx", "rz", "sx", "x"], optimization_level=3, seed_transpiler=7)
                result["optimized"] = optimized.count_ops().get("cx", 0)
                print(json.dumps(result), flush=True)
            results.append(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"qiskit": qiskit_version, "seed_transpiler": 7, "results": results}, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(results)} exact counts; saved {output}", flush=True)


def analytical_count(family: str, colors: int, num_sites: int) -> dict[str, int]:
    """Evaluates finite counting expressions without constructing a quantum circuit.
    :param family: Walk family, motzkin or fredkin.
    :param colors: Number of colors, one or two.
    :param num_sites: Number of sites, even for Fredkin.
    :return: Exact stage counts and their total, plus the nominal unpruned total."""
    if num_sites == 1:
        return {"rotations": 0, "counter": 0, "color": 0, "total": 0, "nominal": 0}
    half_sites = num_sites // 2
    rotations = 0
    for site in range(num_sites - 1):
        height_bound, remaining = min(site, num_sites - site), num_sites - site
        if family == "motzkin":
            up = np.array([2 * np.arcsin(np.sqrt(colors * motzkin_completions(colors, remaining - 1, height + 1) /
                                               motzkin_completions(colors, remaining, height))) for height in range(height_bound + 1)])
            down = np.zeros(height_bound + 1)
            for height in range(1, height_bound + 1):
                fall = motzkin_completions(colors, remaining - 1, height - 1)
                down[height] = np.arcsin(np.sqrt(fall / (fall + motzkin_completions(colors, remaining - 1, height))))
            rotations += prefix_cx_count(up) + 2 * prefix_cx_count(down)
        else:
            up = np.array([2 * np.arcsin(np.sqrt((height + 2) * (remaining - height) / (2 * remaining * (height + 1))))
                           for height in range(site % 2, height_bound + 1, 2)])
            rotations += prefix_cx_count(up)
    if family == "motzkin":
        counter = 2 * width_sum(half_sites, True) + 2 * num_sites - 7
        if num_sites % 2:
            width = half_sites.bit_length()
            counter += 2 * width + 2 + counter_cx_count(width)
        color = 10 * (num_sites ** 2 // 4) - num_sites - 4 if colors == 2 else 0
        nominal_rotations = 3 * (2 * sum(prefix_multiplexor_cx_cost(value) for value in range(2, half_sites + 2)) - 2 -
                                (1 - num_sites % 2) * prefix_multiplexor_cx_cost(half_sites + 1))
    else:
        counter = 4 * width_sum(half_sites // 2, False)
        if half_sites % 2 == 0:
            counter -= 2 * counter_cx_count((half_sites // 2).bit_length())
        color = 38 * (half_sites ** 2 // 4) + 32 * ((half_sites + 1) // 2) - 2 * half_sites - 15 if colors == 2 else 0
        nominal_rotations = 4 * sum(prefix_multiplexor_cx_cost(value) for value in range(2, half_sites // 2 + 2)) - \
            (3 - 2 * (half_sites % 2)) * prefix_multiplexor_cx_cost(half_sites // 2 + 1)
    return {"rotations": rotations, "counter": counter, "color": color, "total": rotations + counter + color,
            "nominal": nominal_rotations + counter + color}


@cache
def motzkin_completions(colors: int, remaining: int, height: int) -> int:
    """Counts nonnegative Motzkin completions by choosing flat positions and using the ballot theorem.
    :param colors: Number of colors available to each newly opened pair.
    :param remaining: Number of steps remaining.
    :param height: Initial height whose already-open pairs have fixed colors.
    :return: Number of colored completions ending at height zero."""
    return sum(comb(remaining, 2 * pairs + height) * colors ** pairs * (height + 1) * comb(2 * pairs + height, pairs) // (pairs + height + 1)
               for pairs in range((remaining - height) // 2 + 1))


def prefix_cx_count(angles: ndarray[float], eps: float = 1e-10) -> int:
    """Counts prefix synthesis exactly, including equal-half and Walsh-coefficient pruning.
    :param angles: Reachable prefix of the controlled Ry angle table.
    :param eps: Absolute threshold used by the circuit synthesizer.
    :return: Number of CX operations emitted by prefix synthesis."""
    if np.max(np.abs(angles)) < eps or angles.size == 1:
        return 0
    width = (angles.size - 1).bit_length()
    half = 2 ** (width - 1)
    low, high = angles[:half], angles[half:]
    delta = (low[:angles.size - half] - high) / 2
    if np.max(np.abs(delta)) < eps:
        return prefix_cx_count(low, eps)
    if 2 * half <= half + 2 + prefix_multiplexor_cx_cost(high.size):
        return full_cx_count(np.pad(angles, (0, 2 * half - angles.size)), eps)
    effective_delta = apply_uniformly_controlled_ry_prefix(None, delta, list(range(width - 1)), width, eps)
    return full_cx_count(low - effective_delta, eps) + 2 + prefix_cx_count(delta, eps)


def full_cx_count(angles: ndarray[float], eps: float) -> int:
    """Counts parity changes between retained Walsh coefficients in Gray-code order.
    :param angles: Full power-of-two controlled Ry angle table.
    :param eps: Absolute threshold used to retain Walsh coefficients.
    :return: CX count, including the final return to zero parity."""
    if np.max(np.abs(angles)) < eps:
        return 0
    coefficients = walsh_hadamard_transform(angles)
    retained = [index ^ (index >> 1) for index in range(angles.size) if abs(coefficients[index ^ (index >> 1)]) >= eps]
    return sum((left ^ right).bit_count() for left, right in zip([0, *retained], [*retained, 0]))


def width_sum(bound: int, motzkin: bool) -> int:
    """Sums counter costs by grouping heights with the same binary width.
    :param bound: Largest counter value in the sum.
    :param motzkin: Whether to include Motzkin complement and direction-control operations.
    :return: Sum of the counter-stage costs over values one through bound."""
    return sum((min(bound, 2 ** width - 1) - 2 ** (width - 1) + 1) *
               (counter_cx_count(width) + (2 * width + 2 if motzkin else 0)) for width in range(1, bound.bit_length() + 1))


def counter_cx_count(width: int) -> int:
    """Counts a controlled increment or decrement from the carry-chain construction.
    :param width: Number of counter qubits.
    :return: CX count after decomposition, before optimization."""
    return (0, 1, 7)[width] if width < 3 else 7 * width - 6


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--max-sites", type=int, default=40)
    parser.add_argument("--large-sites", type=int, nargs="*", default=[64, 80, 128])
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "out" / "cx_counts.json")
    arguments = parser.parse_args()
    verify_counts(arguments.max_sites, arguments.large_sites, arguments.output)
