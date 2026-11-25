"""Defines area-weighted Motzkin and Fredkin states, whose deformation controls the height a cut carries.

The uniform Motzkin state superposes every walk with the same amplitude, and a cut of it carries the entanglement it
does because the stack standing there is free to be as deep as the walk can climb: that depth spreads over the square
root of the chain, and every unmatched step it holds carries a color the two halves have to agree on. Weighting a walk
by t to the area it encloses with the axis is what moves that depth. Below one the weight prices every climb, leaving
the walk pinned to zero and a cut carrying a bounded stack however long the chain grows; above one it pays for the
climb instead, collapsing the state onto the walk of largest area, the triangle that climbs to the middle of the chain
and comes back down, whose unmatched steps number half the chain and are all a cut down the middle has to agree on. The
uniform state sits on the boundary between the two, which is where the square root it carries comes from. A Fredkin
walk has no flat steps, so the same deformation weighs its Dyck paths through a recurrence without that branch. The phases
are Zhang, Ahmadain and Klich, PNAS 114:5142; the gap above one is exponentially small in the length of the chain,
Levine and Movassagh, arXiv:1611.03147.

Nothing of the sequential generation changes but the table its rotations are read off. A step from height h to height
k contributes the trapezoidal area (h + k) / 2, so the area splits at any site into what the prefix has enclosed and
what the rest will enclose. The prefix's weight is common to every completion and cancels from the conditional
probabilities. The table stores W[sites_left][height], the sum of t ** (2 * area) over the completions from that height
to zero, using their geometric area without an extra factor for the starting height. The up, flat and down branches
carry the local step weights t ** (2 * h + 1), t ** (2 * h) and t ** (2 * h - 1), respectively. Those factors enter both
the recurrence and the rotation probabilities. A Fredkin down step is the remaining branch of its up-step rotation.

The weights are exact fractions rather than floats. A forty-site walk encloses an area of four hundred, which a weight
of three already carries a single walk past what a float holds, long before the counts it stands in for get anywhere
near, and the entropy of a cut multiplies two such weights together. The uncolored preparations use one up-step
branch instead of two and omit the color qubits and stack through the existing one-color layouts."""
from abc import ABC
from dataclasses import dataclass
from fractions import Fraction
from typing import ClassVar

import numpy as np

from spin_chain_state_prep.limbo.alt_prep import OneColorFredkinDepthPrep, OneColorMotzkinDepthPrep
from spin_chain_state_prep.preparation import FredkinAncillaPrep, MotzkinCXPrep, MotzkinDepthPrep, TwoColorPrep

__all__ = ["WeightedMotzkinPrep", "WeightedMotzkinCXPrep", "WeightedFredkinPrep", "OneColorWeightedMotzkinPrep", "OneColorWeightedFredkinPrep"]


@dataclass
class WeightedPrep(TwoColorPrep, ABC):
    """Supplies exact area-weighted completion tables and up-step angles for either walk family and color count.
    :var weight: Weight t a walk carries per unit of the area it encloses, one for the uniform state, below one for the
        phase whose cuts stay bounded and above one for the phase whose cuts grow with the chain.
    :var has_flat_step: Whether a site may stand still instead of stepping.
    :var num_colors: Number of colors available to an up step."""
    weight: Fraction
    has_flat_step: ClassVar[bool]
    num_colors: ClassVar[int] = 2

    def build_completion_counts(self, num_sites: int) -> list[list[Fraction]]:
        """Builds counts[sites_left][height] for the weight of this family's completions from a height.
        Each entry sums t ** (2 * area) over the completions from its height to zero, with area measured geometrically:
        a step from h to k encloses (h + k) / 2. An up step has num_colors choices; a down step's color is fixed.
        :param num_sites: Number of sites in the walk.
        :return: Exact squared-amplitude completion weights W indexed by remaining sites and current height, with
            heights bounded by half the chain length and no extra starting-height factor."""
        area_weight = self.weight ** 2
        max_height = num_sites // 2
        counts = [[Fraction(0)] * (max_height + 2) for _ in range(num_sites + 1)]
        counts[0][0] = Fraction(1)
        for sites_left in range(1, num_sites + 1):
            for height in range(max_height + 1):
                counts[sites_left][height] = area_weight ** height * (self.num_colors * self.weight * counts[sites_left - 1][height + 1]
                    + (counts[sites_left - 1][height] if self.has_flat_step else 0) + (counts[sites_left - 1][height - 1] / self.weight if height else 0))
        return counts

    def up_step_angle(self, counts: list[list[Fraction]], sites_left: int, height: int) -> float:
        """Computes the Ry angle encoding the conditional probability of an up step.
        The up branch combines its color choices with t ** (2 * height + 1), the squared-amplitude weight of this step.
        :param counts: Geometric completion weights W indexed by remaining sites and current height.
        :param sites_left: Remaining sites, including the current one.
        :param height: Current walk height.
        :return: Rotation angle encoding the up-step probability, or zero when the height is unreachable."""
        if counts[sites_left][height] == 0:
            return 0
        probability = self.num_colors * self.weight ** (2 * height + 1) * counts[sites_left - 1][height + 1] / counts[sites_left][height]
        return 2 * np.arcsin(np.sqrt(float(probability)))


class WeightedMotzkinPrep(WeightedPrep, MotzkinDepthPrep):
    """Prepares an exact area-weighted 2-colored Motzkin state while minimizing circuit depth.
    :var weight: Weight t a walk's amplitude carries per unit of area.
    :var has_flat_step: Allows a Motzkin site to stand still."""
    has_flat_step: ClassVar[bool] = True

    def down_step_angle(self, counts: list[list[Fraction]], sites_left: int, height: int) -> float:
        """Computes the Ry angle encoding a Motzkin down step conditioned on not taking an up step.
        The flat and down branches carry step weights t ** (2 * height) and t ** (2 * height - 1). Their common factor
        cancels, leaving the flat completion weight multiplied by t relative to the down completion weight.
        :param counts: Geometric completion weights W indexed by remaining sites and current height.
        :param sites_left: Remaining sites, including the current one.
        :param height: Current bracket height.
        :return: Rotation angle encoding the conditional down-step probability, or zero at height zero, where no down step exists."""
        if height == 0:
            return 0
        total = self.weight * counts[sites_left - 1][height] + counts[sites_left - 1][height - 1]
        return 2 * np.arcsin(np.sqrt(float(counts[sites_left - 1][height - 1] / total)))


class WeightedMotzkinCXPrep(WeightedMotzkinPrep, MotzkinCXPrep):
    """Prepares an exact area-weighted 2-colored Motzkin state using CX-efficient color-stack operations.
    :var weight: Weight t a walk's amplitude carries per unit of area.
    :var has_flat_step: Allows a Motzkin site to stand still."""
    update_stack = MotzkinCXPrep.update_stack


class WeightedFredkinPrep(WeightedPrep, FredkinAncillaPrep):
    """Prepares an exact area-weighted 2-colored Fredkin state while minimizing CX count and circuit depth.
    :var weight: Weight t a walk's amplitude carries per unit of area.
    :var has_flat_step: Requires a Fredkin site to take an up or down step."""
    has_flat_step: ClassVar[bool] = False


class OneColorWeightedMotzkinPrep(WeightedMotzkinPrep, OneColorMotzkinDepthPrep):
    """Prepares an exact uncolored area-weighted Motzkin state using the shared CX- and depth-efficient circuit.
    :var weight: Weight t a walk's amplitude carries per unit of area.
    :var has_flat_step: Allows a Motzkin site to stand still.
    :var num_colors: Fixes every step to the single color, removing color qubits and stack operations."""
    num_colors: ClassVar[int] = 1


class OneColorWeightedFredkinPrep(WeightedFredkinPrep, OneColorFredkinDepthPrep):
    """Prepares an exact uncolored area-weighted Fredkin state using the shared CX- and depth-efficient circuit.
    :var weight: Weight t a walk's amplitude carries per unit of area.
    :var has_flat_step: Requires a Fredkin site to take an up or down step.
    :var num_colors: Fixes every step to the single color, removing color qubits and stack operations."""
    num_colors: ClassVar[int] = 1
