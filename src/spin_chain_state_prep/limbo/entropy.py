"""Computes the entanglement entropy of the walk states across a cut.

Cutting the chain after some site splits every word of the state into a prefix and a suffix, and the two halves fit
together exactly when they agree on one label: the color stack standing at the cut, which is the distance of the walk
from zero there together with the colors of the steps still unmatched. A prefix determines that label outright, so the
half-states carrying a given label are supported on disjoint words and are already orthogonal to one another, which
means the Schmidt decomposition of the cut can be read off the walk's own counting without diagonalizing anything.

That still leaves one Schmidt value per stack, and the stacks number num_colors ** (chain length / 2). What makes the
entropy cheap anyway is that neither half can see which colors sit on the stack, only how many, so every stack of the
same depth shares one Schmidt value and the sum over exponentially many of them collapses into a sum over the few
depths a cut can expose, each weighted by how many stacks carry it.

A weight on the words changes what a group's Schmidt value is made of and nothing else. The geometric area is the sum
of the trapezoidal step areas, so it splits at the cut into the area of either half and leaves the two halves weighted
independently. Recoloring a half leaves its area untouched, so its weight still depends on the stack through depth
alone and the collapse survives. Reversal preserves the geometric area, and the weighted table stores these actual
completion weights, so a group's weight is the product of its two half-table entries without an endpoint correction.

The two states whose right half is read off their left one are not of that kind. Their halves are paired site by site
rather than through a label a few numbers wide, so the entanglement across the middle grows with the length of the
chain rather than with its square root. That much they share; what they do with the collapse they do not. The mirror
state keeps it. Its right half names the left one outright, which leaves the reduced state diagonal in the cut pieces
themselves, and two pieces carry the same weight exactly when they stand at the same height, so the sum runs over the
heights a cut can expose as it did before, only with the pieces counted where the stacks used to be. The Hatem state
loses it: a flat step of its closure may exchange places with the step that follows it, so a right half no longer names
the left half it closes, and the reduced state has to be diagonalized rather than read off. It is built as the cut's
own matrix out of the enumerated words, which is what limits that one to the chains enumeration reaches.

A negative mirror allows every left-half step sequence and factorizes into independent maximally entangled mirrored
pairs. Each pair crossing the cut contributes log2(3) bits for Motzkin or one bit for Fredkin."""
import math
from collections import defaultdict
from fractions import Fraction

import numpy as np

from spin_chain_state_prep.limbo.alt_prep import get_walk_prep
from spin_chain_state_prep.limbo.hatem import Hatem
from spin_chain_state_prep.limbo.mirror import get_mirror_prep
from spin_chain_state_prep.limbo.weighted import OneColorWeightedFredkinPrep, OneColorWeightedMotzkinPrep, WeightedFredkinPrep, WeightedMotzkinPrep

__all__ = ["get_entanglement_entropy", "get_hatem_entanglement_entropy", "get_mirror_entanglement_entropy",
           "get_negative_mirror_entanglement_entropy", "get_weighted_entanglement_entropy"]


def get_entanglement_entropy(state_type: str, num_sites: int, cut: int) -> float:
    """Computes the entanglement entropy in bits between the sites before a cut and the sites after it.
    :param state_type: Variant name as named by get_walk_prep, whose last character gives the number of colors and
        whose _alt marks the walk that may leave zero from below.
    :param num_sites: Number of sites in the walk.
    :param cut: Number of sites on the near side of the cut, so that a cut of zero or of num_sites splits off nothing.
    :return: Von Neumann entropy of either half's reduced state, in bits."""
    # Reversing a prefix turns it into a completion: the pairs it matched within itself stay pairs, each free to take
    # any color, and the away steps it left unmatched become the steps a completion has to match against the stack it
    # inherits, each forced to one color. Both readings weight a walk the same way, so this one table counts the words
    # on either side of the cut, at every depth a cut can expose.
    counts = get_walk_prep(state_type).build_completion_counts(num_sites)
    num_colors, is_confined = int(state_type[-1]), "_alt" not in state_type
    # An unconfined walk stands on either side of zero at any nonzero depth, which doubles the stacks the depth carries.
    groups = [(num_colors ** depth * (1 if is_confined or not depth else 2), counts[cut][depth] * counts[num_sites - cut][depth])
              for depth in range(min(cut, num_sites - cut) + 1)]
    return get_schmidt_entropy(groups)


def get_negative_mirror_entanglement_entropy(family: str, num_sites: int, cut: int) -> float:
    """Computes negative-mirror entropy by counting maximally entangled pairs crossing the cut.
    Each crossing pair has three equal Schmidt values for Motzkin or two for Fredkin, and the pairs are independent.
    :param family: Walk family of the negative mirror, either motzkin or fredkin.
    :param num_sites: Even number of sites in the chain.
    :param cut: Number of sites on the near side of the cut.
    :return: Von Neumann entropy in bits, min(cut, num_sites - cut) times the entropy of one mirrored pair."""
    return min(cut, num_sites - cut) * log2({"motzkin": 3, "fredkin": 2}[family])


def get_schmidt_entropy(groups: list[tuple[int, int | Fraction]]) -> float:
    """Computes the entropy in bits of a Schmidt spectrum handed over in groups of equally weighted values.
    A cut of a walk state exposes far more Schmidt values than it does distinct ones, so the spectrum is counted rather
    than listed: what the sum runs over is the labels a cut can carry, each standing for all the values that share it.
    :param groups: One entry per group of equal Schmidt values, holding how many values the group holds and the
        unnormalized weight each of them carries. A group holding no values, or values of no weight, contributes
        nothing and may be handed over as readily as any other.
    :return: Von Neumann entropy of the spectrum, in bits."""
    log_total = log2(sum(size * weight for size, weight in groups))
    # A group contributes its whole share of the probability against its one value's surprisal. The share is
    # exponentiated from its logarithm because both it and the counts it comes from outgrow floating point long before
    # the chain does.
    return sum(2 ** (log2(size * weight) - log_total) * (log_total - log2(weight)) for size, weight in groups if size and weight)


def log2(value: int | Fraction) -> float:
    """Computes the base-2 logarithm of an exact number, whatever its size.
    A Schmidt weight is a count or an area weight, and either of them outgrows floating point long before the chain
    does, so the logarithm is taken over the numerator and the denominator apart, each of which is an integer and so
    one math.log2 reads off however large it grows.
    :param value: Positive integer or fraction.
    :return: Base-2 logarithm of that number."""
    return math.log2(value.numerator) - math.log2(value.denominator)


def get_weighted_entanglement_entropy(family: str, num_colors: int, weight: Fraction, num_sites: int, cut: int) -> float:
    """Computes the entanglement entropy in bits across a cut of an area-weighted walk chain.
    The two halves are read as the uniform walk's are, each of them a prefix that reversal turns into a completion, and
    the depth of the stack they meet on is what groups the values. What any one value weighs is no longer the prefixes
    carrying that stack against the completions closing it, but what either side of it weighs under the deformation.
    :param family: Walk family to weigh, either motzkin or fredkin.
    :param num_colors: Number of step colors, one for an uncolored state or two for a colored state.
    :param weight: Weight t a walk carries per unit of the area it encloses.
    :param num_sites: Number of sites in the chain, even for Fredkin.
    :param cut: Number of sites on the near side of the cut, so that a cut of zero or of num_sites splits off nothing.
    :return: Von Neumann entropy of either half's reduced state, in bits."""
    preparations = {("motzkin", 1): OneColorWeightedMotzkinPrep, ("motzkin", 2): WeightedMotzkinPrep,
                    ("fredkin", 1): OneColorWeightedFredkinPrep, ("fredkin", 2): WeightedFredkinPrep}
    counts = preparations[family, num_colors](weight).build_completion_counts(num_sites)
    return get_schmidt_entropy([(num_colors ** depth, counts[cut][depth] * counts[num_sites - cut][depth])
                                for depth in range(min(cut, num_sites - cut) + 1)])


def get_mirror_entanglement_entropy(family: str, num_sites: int, cut: int) -> float:
    """Computes the entanglement entropy in bits between the sites before a cut of a mirror chain and the sites after it.
    Whichever side of the cut holds the middle of the chain also holds the reflection of everything on the other side,
    so it names the whole word and the pieces standing on the near side are orthogonal already. That leaves the reduced
    state diagonal in those pieces, with one Schmidt value per piece, weighted by the left halves the piece can still
    grow into. How many those are depends on the piece only through the height it stands at, which is what groups the
    values: a group per height, holding the pieces that reach it and weighted by what any one of them completes into.
    :param family: Walk family the mirror chain is built on, either motzkin or fredkin.
    :param num_sites: Even number of sites in the chain.
    :param cut: Number of sites on the near side of the cut, so that a cut of zero or of num_sites splits off nothing.
    :return: Von Neumann entropy of either half's reduced state, in bits."""
    # The right half of the chain is the left one read backwards, so a cut of it exposes what the cut mirroring it does.
    cut = min(cut, num_sites - cut)
    # Reversing a piece turns it into a completion, so the pieces reaching a height are counted by the confined
    # colorless walk's own completions from that height, which is the table the whole-word states are counted by. A
    # family that steps at every site reaches only the heights of its cut's own parity, leaving the rest of that table
    # at zero and the groups they would have stood for empty.
    pieces = get_walk_prep(f"{family}_1").build_completion_counts(num_sites)
    completions = get_mirror_prep(family).build_completion_counts(num_sites)
    return get_schmidt_entropy([(pieces[cut][height], completions[num_sites - cut][height]) for height in range(cut + 1)])


def get_hatem_entanglement_entropy(num_sites: int, cut: int) -> float:
    """Computes the entanglement entropy in bits between the sites before a cut of a Hatem chain and the sites after it.
    Every word is split at the cut and its two pieces are entered into the matrix of the cut, whose singular values are
    the Schmidt values of the state. The reduced state is built as that matrix against its own transpose, which is the
    smaller of the two ways round: the words are far more numerous than the left halves they are built from, and it is
    the left halves the matrix is indexed by.
    :param num_sites: Even number of sites in the chain.
    :param cut: Number of sites on the near side of the cut, so that a cut of zero or of num_sites splits off nothing.
    :return: Von Neumann entropy of either half's reduced state, in bits."""
    words = Hatem.target_indices(num_sites)
    rows, pairings = {}, defaultdict(list)
    for word in words:
        pairings[word >> 2 * cut].append(rows.setdefault(word & (1 << 2 * cut) - 1, len(rows)))
    density = np.zeros((len(rows), len(rows)))
    # Two left halves meet in the reduced state exactly as often as they close into the same right half.
    for shared in pairings.values():
        density[np.ix_(shared, shared)] += 1
    values = np.linalg.eigvalsh(density / len(words))
    values = values[values > np.max(values) * 1e-14]
    return -float(np.sum(values * np.log2(values)))
