"""Checks negative-mirror and weighted-walk entropy formulas against independently reduced circuit statevectors."""

from fractions import Fraction

import numpy as np
from pytest import mark
from qiskit.quantum_info import Statevector, entropy, partial_trace

from spin_chain_state_prep.limbo.entropy import get_negative_mirror_entanglement_entropy, get_weighted_entanglement_entropy
from spin_chain_state_prep.limbo.negative_mirror import OneColorNegativeFredkinMirrorPrep, OneColorNegativeMotzkinMirrorPrep, \
    OneColorNegativeFredkinMirrorSGPrep, OneColorNegativeMotzkinMirrorSGPrep
from spin_chain_state_prep.limbo.weighted import OneColorWeightedFredkinPrep, OneColorWeightedMotzkinPrep, WeightedFredkinPrep, WeightedMotzkinPrep


@mark.parametrize("family", ("motzkin", "fredkin"))
@mark.parametrize("sequential", (False, True))
def test_negative_mirror_entropy(family: str, sequential: bool):
    """Checks the independent-pair entropy formula against circuit reductions at every cut of small chains.
    :param family: Walk family whose negative-mirror state is simulated.
    :param sequential: Whether to simulate the site-by-site preparation instead of mirrored pairs."""
    preparations = {"motzkin": (OneColorNegativeMotzkinMirrorPrep, OneColorNegativeMotzkinMirrorSGPrep),
                    "fredkin": (OneColorNegativeFredkinMirrorPrep, OneColorNegativeFredkinMirrorSGPrep)}
    preparation = preparations[family][sequential]()
    qubits_per_site = {"motzkin": 2, "fredkin": 1}[family]
    for num_sites in (2, 4, 6):
        state = Statevector(preparation.prepare(num_sites))
        for cut in range(num_sites + 1):
            traced_qubits = range(qubits_per_site * cut, state.num_qubits) if cut <= num_sites // 2 else range(qubits_per_site * cut)
            expected = entropy(partial_trace(state, traced_qubits), base=2)
            np.testing.assert_allclose(get_negative_mirror_entanglement_entropy(family, num_sites, cut), expected, atol=1e-10, rtol=0)


@mark.parametrize("family", ("motzkin", "fredkin"))
@mark.parametrize("num_colors", (1, 2))
@mark.parametrize("weight", (Fraction(1, 2), Fraction(1), Fraction(2)))
def test_weighted_entropy(family: str, num_colors: int, weight: Fraction):
    """Checks the grouped Schmidt formula against circuit reductions at every cut and below, at, and above unit weight.
    :param family: Walk family whose area-weighted state is simulated.
    :param num_colors: Number of colors, one for uncolored or two for colored states.
    :param weight: Weight t applied to each unit of walk area."""
    preparations = {("motzkin", 1): OneColorWeightedMotzkinPrep, ("motzkin", 2): WeightedMotzkinPrep,
                    ("fredkin", 1): OneColorWeightedFredkinPrep, ("fredkin", 2): WeightedFredkinPrep}
    preparation = preparations[family, num_colors](weight)
    for num_sites in (2, 4):
        state = Statevector(preparation.prepare(num_sites))
        for cut in range(num_sites + 1):
            traced_qubits = range(preparation.layout_class.qubits_per_site * cut, state.num_qubits) \
                if cut <= num_sites // 2 else range(preparation.layout_class.qubits_per_site * cut)
            expected = entropy(partial_trace(state, traced_qubits), base=2)
            np.testing.assert_allclose(get_weighted_entanglement_entropy(family, num_colors, weight, num_sites, cut), expected, atol=1e-10, rtol=0)
