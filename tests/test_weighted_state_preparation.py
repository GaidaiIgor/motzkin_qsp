"""Checks area-weighted Motzkin and Fredkin preparations against independently computed walk areas."""
from fractions import Fraction
from itertools import accumulate, pairwise, product
from sys import float_info

import numpy as np
from pytest import mark
from qiskit.quantum_info import Statevector

from spin_chain_state_prep.limbo.alt_prep import OneColorFredkinDepthPrep, OneColorMotzkinDepthPrep
from spin_chain_state_prep.limbo.weighted import OneColorWeightedFredkinPrep, OneColorWeightedMotzkinPrep, WeightedFredkinPrep, \
    WeightedMotzkinCXPrep, WeightedMotzkinPrep, WeightedPrep
from spin_chain_state_prep.preparation import FredkinAncillaPrep, MotzkinCXPrep, MotzkinDepthPrep

WEIGHTED_PREPARATIONS = (WeightedMotzkinPrep, WeightedMotzkinCXPrep, WeightedFredkinPrep, OneColorWeightedMotzkinPrep, OneColorWeightedFredkinPrep)


@mark.parametrize("preparation_class", WEIGHTED_PREPARATIONS)
@mark.parametrize("weight", (Fraction(1, 2), Fraction(1), Fraction(2)))
def test_completion_weights_match_geometric_area(preparation_class: type[WeightedPrep], weight: Fraction):
    """Checks every table entry against enumerated suffixes weighted by their trapezoidal geometric areas.
    :param preparation_class: Weighted preparation defining the allowed steps and color multiplicities.
    :param weight: Amplitude factor per unit of geometric area."""
    preparation = preparation_class(weight)
    counts = preparation.build_completion_counts(6)
    for sites_left in range(7):
        for height in range(4):
            expected = Fraction(0)
            for steps in product((-1, 0, 1) if preparation.has_flat_step else (-1, 1), repeat=sites_left):
                heights = list(accumulate(steps, initial=height))
                if heights[-1] != 0 or min(heights) < 0 or max(heights) > 3:
                    continue
                twice_area = sum(start + end for start, end in pairwise(heights))
                expected += preparation.num_colors ** steps.count(1) * weight ** twice_area
            assert counts[sites_left][height] == expected


@mark.parametrize("preparation_class", WEIGHTED_PREPARATIONS)
@mark.parametrize("weight", (Fraction(1, 2), Fraction(1), Fraction(2)))
def test_exact_area_weighted_state(preparation_class: type[WeightedPrep], weight: Fraction):
    """Checks completion weights and every circuit amplitude against t raised to the independently decoded walk area.
    :param preparation_class: Weighted preparation whose family supplies the word encoding.
    :param weight: Amplitude factor per unit of area, below, at, or above the uniform value."""
    preparation = preparation_class(weight)
    for num_sites in range(1, 5) if preparation.has_flat_step else range(2, 7, 2):
        indices = preparation.target_indices(num_sites)
        weights = [weight ** walk_area(index, num_sites, preparation.layout_class.qubits_per_site, preparation.has_flat_step) for index in indices]
        normalization = sum(value ** 2 for value in weights)
        assert preparation.build_completion_counts(num_sites)[num_sites][0] == normalization
        circuit = preparation.prepare(num_sites)
        target = np.zeros(2 ** circuit.num_qubits)
        target[indices] = [np.sqrt(float(value ** 2 / normalization)) for value in weights]
        np.testing.assert_allclose(Statevector(circuit).data, target, atol=1e-10, rtol=0)


@mark.parametrize("preparation_class", WEIGHTED_PREPARATIONS)
def test_unit_weight_matches_uniform_counts(preparation_class: type[WeightedPrep]):
    """Checks that unit weight recovers every entry of the uniform completion table, including unreachable heights.
    :param preparation_class: Weighted preparation to evaluate at unit weight."""
    uniform_class = {WeightedMotzkinPrep: MotzkinDepthPrep, WeightedMotzkinCXPrep: MotzkinCXPrep, WeightedFredkinPrep: FredkinAncillaPrep,
                     OneColorWeightedMotzkinPrep: OneColorMotzkinDepthPrep, OneColorWeightedFredkinPrep: OneColorFredkinDepthPrep}[preparation_class]
    assert preparation_class(Fraction(1)).build_completion_counts(12) == uniform_class.build_completion_counts(12)


@mark.parametrize("preparation_class", WEIGHTED_PREPARATIONS)
def test_angles_handle_weights_beyond_float_range(preparation_class: type[WeightedPrep]):
    """Checks that completion weights stay exact and their probability ratios yield finite angles after float overflow.
    :param preparation_class: Weighted preparation whose forty-site table exceeds floating-point range."""
    preparation = preparation_class(Fraction(3))
    counts = preparation.build_completion_counts(40)
    assert isinstance(counts[40][0], Fraction)
    assert counts[40][0] > Fraction.from_float(float_info.max)
    for prepared_sites in range(40):
        for height in range(min(prepared_sites, 40 - prepared_sites) + 1):
            assert np.isfinite(preparation.up_step_angle(counts, 40 - prepared_sites, height))


def walk_area(index: int, num_sites: int, qubits_per_site: int, has_flat_step: bool) -> int:
    """Sums the landing heights of the steps decoded from a walk's basis index.
    :param index: Little-endian basis index of a valid colored walk.
    :param num_sites: Number of sites encoded in the index.
    :param qubits_per_site: Number of qubits encoding a site's step and optional color.
    :param has_flat_step: Whether the encoding has a separate down-step qubit.
    :return: Area enclosed by the walk and the height-zero axis."""
    height, area = 0, 0
    for site in range(num_sites):
        up = index >> (qubits_per_site * site) & 1
        down = index >> (qubits_per_site * site + 1) & 1 if has_flat_step else 1 - up
        height += up - down
        area += height
    return area
