"""Prepares uncolored mirror Motzkin and Fredkin chains whose paths may pass below height zero.

Every left-half sequence of the family's steps is allowed. Reversing that sequence and negating its steps gives the
right half, so the chain returns to zero. The uniform state factorizes into mirrored pairs: Motzkin uses
(|flat, flat> + |up, down> + |down, up>) / sqrt(3), and Fredkin uses (|up, down> + |down, up>) / sqrt(2).
The pair preparations need no ancillary qubits. The SG preparations instead use the common site-by-site template,
tracking absolute height and excursion sign while preparing independent left sites and reflecting the right sites.
Each completed iteration preserves the target's computational-basis probabilities on the prepared prefix."""
from abc import ABC
from itertools import product
from math import asin, pi, sqrt

from qiskit import QuantumCircuit

from spin_chain_state_prep.limbo.alt_prep import AltOneColorFredkinDepthPrep, AltOneColorMotzkinDepthPrep, AltPrep
from spin_chain_state_prep.limbo.mirror import MirrorSGPrep, OneColorFredkinMirrorSGPrep, OneColorMotzkinMirrorSGPrep
from spin_chain_state_prep.preparation import Layout

__all__ = ["OneColorNegativeMotzkinMirrorPrep", "OneColorNegativeFredkinMirrorPrep",
           "OneColorNegativeMotzkinMirrorSGPrep", "OneColorNegativeFredkinMirrorSGPrep"]


class NegativeMirrorSGPrep(MirrorSGPrep, AltPrep, ABC):
    """Generates unrestricted mirror walks one site at a time using completion counts and signed-height registers."""

    def prepare_site(self, circuit: QuantumCircuit, counts: list[list[int]], layout: Layout):
        """Chooses a left site uniformly or reflects a right site while updating the absolute height and excursion sign.
        :param circuit: Circuit receiving one site's preparation and work-register updates.
        :param counts: Completion-count table for unrestricted left halves followed by their reflections.
        :param layout: Layout of the next site in the left-to-right preparation."""
        if layout.prepared_sites < layout.num_sites // 2:
            super().prepare_site(circuit, counts, layout)
            return
        sign_qubit, zero_flag = circuit.num_qubits - 2, circuit.num_qubits - 1
        self.toggle_zero_flag(circuit, layout)
        previous_layout = self.layout_class.at(layout.num_sites, layout.prepared_sites - 1)
        circuit.ccx(zero_flag, previous_layout.site_qubits[0], sign_qubit)
        self.prepare_directions(circuit, counts, layout)
        # A reflected down step starts a negative excursion when the preceding prefix stands at zero.
        if self.has_flat_step:
            circuit.ccx(zero_flag, layout.site_qubits[1], sign_qubit)
        else:
            circuit.x(layout.site_qubits[0])
            circuit.ccx(zero_flag, layout.site_qubits[0], sign_qubit)
            circuit.x(layout.site_qubits[0])
        self.toggle_zero_flag(circuit, layout)
        self.apply_excursion_sign(circuit, layout.site_qubits, sign_qubit)
        self.update_registers(circuit, layout)
        self.apply_excursion_sign(circuit, layout.site_qubits, sign_qubit)

    @classmethod
    def build_completion_counts(cls: type["NegativeMirrorSGPrep"], num_sites: int) -> list[list[int]]:
        """Counts every unrestricted left-half suffix, each of which has exactly one reflected right half.
        :param num_sites: Even number of sites in the chain.
        :return: Completion counts indexed by remaining sites and absolute height."""
        return [[(3 if cls.has_flat_step else 2) ** max(0, sites_left - num_sites // 2)] * (num_sites // 2 + 2)
                for sites_left in range(num_sites + 1)]


class OneColorNegativeMotzkinMirrorPrep:
    """Prepares exact uncolored negative mirror Motzkin states with two qubits per site and no ancillas.
    Each site uses the existing up/down encoding: a flat step leaves both qubits zero, an up step sets the first,
    and a down step sets the second. Every left-half word has the same positive amplitude."""

    def prepare(self, num_sites: int) -> QuantumCircuit:
        """Builds the uniform state over unrestricted left halves and their reflected right halves.
        :param num_sites: Even number of sites in the chain, at least two.
        :return: Preparation circuit using two qubits per site and no ancillary qubits."""
        assert num_sites >= 2 and num_sites % 2 == 0, "the chain splits into two halves, so num_sites has to be even"
        circuit = QuantumCircuit(2 * num_sites)
        for site in range(num_sites // 2):
            up_qubit, down_qubit = 2 * site, 2 * site + 1
            circuit.ry(2 * asin(1 / sqrt(3)), up_qubit)
            circuit.cry(pi / 2, up_qubit, down_qubit, ctrl_state=0)
            circuit.cx(down_qubit, 2 * (num_sites - 1 - site))
            circuit.cx(up_qubit, 2 * (num_sites - 1 - site) + 1)
        return circuit

    @staticmethod
    def target_indices(num_sites: int) -> list[int]:
        """Enumerates every negative mirror word in the little-endian up/down site encoding.
        :param num_sites: Even number of sites in the chain, at least two.
        :return: Basis indices of the 3 ** (num_sites // 2) words in the uniform state."""
        assert num_sites >= 2 and num_sites % 2 == 0, "the chain splits into two halves, so num_sites has to be even"
        return [sum((step << (2 * site)) | (mirror << (2 * (num_sites - 1 - site))) for site, (step, mirror) in enumerate(half))
                for half in product(((0, 0), (1, 2), (2, 1)), repeat=num_sites // 2)]


class OneColorNegativeFredkinMirrorPrep:
    """Prepares exact uncolored negative mirror Fredkin states with one qubit per site and no ancillas.
    Each site uses the existing direction encoding: one means up and zero means down. Every left-half word has the
    same positive amplitude, and each mirrored pair occupies the Bell state (|up, down> + |down, up>) / sqrt(2)."""

    def prepare(self, num_sites: int) -> QuantumCircuit:
        """Builds the uniform state over unrestricted up/down left halves and their reflected right halves.
        :param num_sites: Even number of sites in the chain, at least two.
        :return: Preparation circuit using one qubit per site and no ancillary qubits."""
        assert num_sites >= 2 and num_sites % 2 == 0, "the chain splits into two halves, so num_sites has to be even"
        circuit = QuantumCircuit(num_sites)
        for site in range(num_sites // 2):
            circuit.h(site)
            circuit.cx(site, num_sites - 1 - site)
            circuit.x(num_sites - 1 - site)
        return circuit

    @staticmethod
    def target_indices(num_sites: int) -> list[int]:
        """Enumerates every negative mirror word in the little-endian direction encoding.
        :param num_sites: Even number of sites in the chain, at least two.
        :return: Basis indices of the 2 ** (num_sites // 2) words in the uniform state."""
        assert num_sites >= 2 and num_sites % 2 == 0, "the chain splits into two halves, so num_sites has to be even"
        return [sum((step << site) | ((1 - step) << (num_sites - 1 - site)) for site, step in enumerate(half))
                for half in product((0, 1), repeat=num_sites // 2)]


class OneColorNegativeMotzkinMirrorSGPrep(NegativeMirrorSGPrep, AltOneColorMotzkinDepthPrep):
    """Prepares uncolored negative symmetric Motzkin states through the shared sequential generation template."""
    copy_mirrored_step = OneColorMotzkinMirrorSGPrep.copy_mirrored_step
    target_indices = staticmethod(OneColorNegativeMotzkinMirrorPrep.target_indices)


class OneColorNegativeFredkinMirrorSGPrep(NegativeMirrorSGPrep, AltOneColorFredkinDepthPrep):
    """Prepares uncolored negative symmetric Fredkin states through the shared sequential generation template."""
    copy_mirrored_step = OneColorFredkinMirrorSGPrep.copy_mirrored_step
    target_indices = staticmethod(OneColorNegativeFredkinMirrorPrep.target_indices)
