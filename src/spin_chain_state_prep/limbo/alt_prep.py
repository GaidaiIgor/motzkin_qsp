"""Defines the eight corners of the colored-walk variant cube and the six of them preparation.py does not cover.

The 2-colored Motzkin and Fredkin states of preparation.py are two corners of a cube spanned by three independent bits:
the family (a Motzkin site may stand still where a Fredkin site must step), the confinement (a confined walk never goes
below zero, an unconfined one may leave zero from either side) and the number of colors (a single color forces every
step's color, so nothing is left to match). Each bit enters the walk in one place only, so the six missing corners are
the confined 2-colored preparations with one or two of those places rewritten:

    WalkVariantPrep  (abstract; completion counts, step angles and target words of one corner)
    +-- OneColorPrep  (abstract; drops the color qubit of each site and the stack it feeds)
    |   +-- OneColorMotzkinDepthPrep  ("motzkin_1")
    |   +-- OneColorFredkinDepthPrep  ("fredkin_1")
    +-- AltPrep  (abstract; adds the excursion sign that lets the walk leave zero downward)
        +-- AltMotzkinDepthPrep  ("motzkin_alt_2")
        |   +-- AltOneColorMotzkinDepthPrep  ("motzkin_alt_1")
        +-- AltFredkinDepthPrep  ("fredkin_alt_2")
            +-- AltOneColorFredkinDepthPrep  ("fredkin_alt_1")

Every corner here is depth optimized, that being the only target these variants implement. The colorless ones hand their
qubits out through a layout of their own, a site being one qubit narrower with no color to hold:

    OneColorLayout  (abstract; no color stack)
    +-- OneColorMotzkinLayout  (2 qubits/site: up, down)
    +-- OneColorFredkinLayout  (1 qubit/site: step)"""

from abc import ABC, abstractmethod
from dataclasses import replace
from typing import ClassVar

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import HGate, XGate

from spin_chain_state_prep.preparation import FredkinAncillaPrep, FredkinLayout, Layout, MotzkinDepthPrep, MotzkinLayout, WalkStatePrep

__all__ = ["get_walk_prep"]


def get_walk_prep(state_type: str) -> WalkStatePrep:
    """Resolves the name of a walk variant to its depth-optimized preparation.
    :param state_type: Variant name {family}{confinement}{colors}, where family is motzkin or fredkin, confinement is
        empty for the confined walk or _alt for the unconfined one, and colors is _1 or _2.
    :return: Preparation building that variant's exact state."""
    return {"motzkin_1": OneColorMotzkinDepthPrep, "motzkin_2": MotzkinDepthPrep, "motzkin_alt_1": AltOneColorMotzkinDepthPrep,
            "motzkin_alt_2": AltMotzkinDepthPrep, "fredkin_1": OneColorFredkinDepthPrep, "fredkin_2": FredkinAncillaPrep,
            "fredkin_alt_1": AltOneColorFredkinDepthPrep, "fredkin_alt_2": AltFredkinDepthPrep}[state_type]()


class OneColorLayout(Layout):
    """Hands out a colorless walk's qubits: a site of step qubits alone, and no color stack standing behind them.
    The colored families unpack a site of fixed width wherever they read its step qubits, and a colorless site is one
    qubit short of that, so the vacant color slot is padded back in with the last step qubit. Nothing ever reads the
    padded slot, both operations that would touch a color, the color rotation and the stack update, being empty here."""

    @classmethod
    def at(cls, num_sites: int, prepared_sites: int) -> Layout:
        """Hands the qubits out as the colored layout does, then pads the vacant color slot of the site.
        :param num_sites: Number of sites in the walk.
        :param prepared_sites: Number of sites already prepared, which is the site the layout is for.
        :return: Layout of the registers that site operates on, its color slot aliased to the last step qubit."""
        layout = super().at(num_sites, prepared_sites)
        return replace(layout, site_qubits=[*layout.site_qubits, layout.site_qubits[-1]])

    @classmethod
    def get_stack_qubits(cls, num_sites: int, prepared_sites: int) -> list[int]:
        """Keeps no color stack, a single color leaving every step matched on its own.
        :param num_sites: Number of sites in the walk.
        :param prepared_sites: Number of sites already prepared.
        :return: No stack qubits, at every count of prepared sites."""
        return []


class OneColorMotzkinLayout(OneColorLayout, MotzkinLayout):
    """Lays out a 1-colored Motzkin walk, whose site spends two qubits on an up step and a down step."""
    qubits_per_site: ClassVar[int] = 2


class OneColorFredkinLayout(OneColorLayout, FredkinLayout):
    """Lays out a 1-colored Fredkin walk, whose site spends its single qubit on the direction of its forced step."""
    qubits_per_site: ClassVar[int] = 1


class WalkVariantPrep(WalkStatePrep, ABC):
    """Supplies the completion counts, step angles and target words of one corner of the walk-variant cube.
    All three bits of the cube reach the walk's amplitudes through one quantity, the number of ways a step can be taken,
    so one recurrence counts the completions of every corner. Its height is the distance of the walk from zero, which
    the confined walk reaches from above only and the unconfined one from either side.
    :var num_colors: Number of colors a step away from zero may carry.
    :var has_flat_step: Whether a site may stand still instead of stepping.
    :var is_confined: Whether the walk is barred from going below zero."""
    num_colors: ClassVar[int] = 2
    has_flat_step: ClassVar[bool]
    is_confined: ClassVar[bool] = True

    @classmethod
    def build_completion_counts(cls, num_sites: int) -> list[list[int]]:
        """Builds counts[sites_left][distance] for the completions of this variant.
        :param num_sites: Number of sites in the walk.
        :return: Completion-count table indexed by remaining sites and current distance from zero."""
        counts = [[0] * (num_sites // 2 + 2) for _ in range(num_sites + 1)]
        counts[0][0] = 1
        for sites_left in range(1, num_sites + 1):
            for distance in range(num_sites // 2 + 1):
                counts[sites_left][distance] = cls.away_branches(distance) * counts[sites_left - 1][distance + 1] + \
                    (counts[sites_left - 1][distance] if cls.has_flat_step else 0) + (counts[sites_left - 1][distance - 1] if distance else 0)
        return counts

    @classmethod
    def away_branches(cls, distance: int) -> int:
        """Returns how many ways a step away from zero can be taken at a given distance from zero.
        A step away picks its color, and at zero an unconfined walk also picks the side of zero it leaves for, which is
        the only choice the confinement takes away.
        :param distance: Current distance of the walk from zero.
        :return: Number of distinct away steps available there."""
        return cls.num_colors if cls.is_confined or distance else 2 * cls.num_colors

    @classmethod
    def up_step_angle(cls, counts: list[list[int]], sites_left: int, distance: int) -> float:
        """Computes the Ry angle encoding the conditional probability of a step away from zero.
        :param counts: Completion-count table indexed by remaining sites and current distance from zero.
        :param sites_left: Remaining sites, including the current one.
        :param distance: Current distance of the walk from zero.
        :return: Rotation angle encoding the away-step probability, or zero where that distance is unreachable."""
        if counts[sites_left][distance] == 0:
            return 0
        return 2 * np.arcsin(np.sqrt(cls.away_branches(distance) * counts[sites_left - 1][distance + 1] / counts[sites_left][distance]))

    @classmethod
    def target_indices(cls, num_sites: int) -> list[int]:
        """Returns little-endian basis indices of every word of this variant, in the site encoding of its layout.
        :param num_sites: Number of sites in the walk.
        :return: Basis indices whose encoded words return to zero and, where two colors exist, match them."""
        def record(pos: int, stack: list[int], height: int, index: int):
            """Adds valid encoded words through a depth-first traversal.
            :param pos: Index of the next site to encode.
            :param stack: Colors of the steps still unmatched, in traversal order.
            :param height: Signed height the walk has reached.
            :param index: Little-endian basis index encoded so far."""
            if pos == num_sites:
                if not height:
                    indices.append(index)
                return
            if abs(height) > num_sites - pos:
                return
            # A site writes its up step to its first qubit and, where it has a color to choose, that color to its last;
            # a down step sets the qubit between them, or none at all where the site has a single qubit to write to.
            bit, color_shift = cls.layout_class.qubits_per_site * pos, cls.layout_class.qubits_per_site * (pos + 1) - 1
            if cls.has_flat_step:
                record(pos + 1, stack, height, index)
            for direction, step_mask in ((1, 1 << bit), (-1, 1 << (bit + 1) if cls.has_flat_step else 0)):
                if cls.is_confined and height + direction < 0:
                    continue
                if cls.num_colors == 1:
                    record(pos + 1, stack, height + direction, index | step_mask)
                elif height * direction >= 0:
                    for color in (0, 1):
                        stack.append(color)
                        record(pos + 1, stack, height + direction, index | step_mask | (color << color_shift))
                        stack.pop()
                else:
                    color = stack.pop()
                    record(pos + 1, stack, height + direction, index | step_mask | (color << color_shift))
                    stack.append(color)

        indices = []
        record(0, [], 0, 0)
        return indices


class OneColorPrep(WalkVariantPrep, ABC):
    """Strips the color out of a 2-colored preparation, leaving the walk with nothing but its height.
    One color is no degree of freedom: every step's color is forced, so there is nothing to match and the stack that
    does the matching disappears along with the color qubit of each site. What is left is the height counter and the
    branch rotations it controls, which the confined 2-colored preparation already builds."""
    num_colors: ClassVar[int] = 1

    def prepare_color(self, circuit: QuantumCircuit, layout: Layout):
        """Leaves the site alone, a single color being nothing to choose.
        :param circuit: Circuit left untouched.
        :param layout: Layout of the site being prepared."""

    def update_stack(self, circuit: QuantumCircuit, layout: Layout):
        """Leaves the walk alone, there being no color stack to push onto or pop from.
        :param circuit: Circuit left untouched.
        :param layout: Layout of the site being prepared."""


class OneColorMotzkinDepthPrep(OneColorPrep, MotzkinDepthPrep):
    """Prepares an exact 1-colored Motzkin state while minimizing circuit depth."""
    layout_class: ClassVar[type[Layout]] = OneColorMotzkinLayout
    has_flat_step: ClassVar[bool] = True


class OneColorFredkinDepthPrep(OneColorPrep, FredkinAncillaPrep):
    """Prepares an exact 1-colored Fredkin state while minimizing circuit depth."""
    layout_class: ClassVar[type[Layout]] = OneColorFredkinLayout
    has_flat_step: ClassVar[bool] = False


class AltPrep(WalkVariantPrep, ABC):
    """Lets a walk leave zero downward as well as upward, on the registers the confined preparation already keeps.
    Dropping the confinement leaves walks over the same steps that still return to zero but may dip below it on the way.
    The color matching generalizes the only way it can: the stack holds the steps that are still unmatched, and since a
    walk can only be unmatched on one side of zero at a time, the stack depth is the distance of the walk from zero. A
    step away from zero pushes a fresh color and a step back toward zero pops the color it has to carry, exactly as up
    and down steps do in the confined walk, with the roles of up and down exchanged for as long as the walk runs below
    zero.
    That exchange is all this adds. The walk runs on its distance from zero, in the confined preparation's height
    counter and its unchanged color stack, so the whole of that preparation carries over onto a pair of away and toward
    step qubits. Two qubits are appended past the counter: the first signs the excursion the walk is currently on, and
    the second flags a distance of zero, the one place where a step in either direction leads away and so has a side to
    choose."""
    is_confined: ClassVar[bool] = False

    def get_num_ancillas(self, num_sites: int) -> int:
        """Adds the excursion sign qubit and its zero flag to the counter the confined preparation keeps.
        :param num_sites: Number of sites in the walk.
        :return: Number of ancillary qubits, the confined counter plus the two qubits the sign needs."""
        return super().get_num_ancillas(num_sites) + 2

    def prepare_site(self, circuit: QuantumCircuit, counts: list[list[int]], layout: Layout):
        """Prepares one site on its away and toward step qubits, and settles the excursion sign around it.
        The confined preparation's up qubit becomes the step away from zero and its down qubit the step back toward it,
        which leaves the counter and stack updates it builds untouched. The two are swapped into their physical order at
        the end, once the sign of the excursion this step belongs to is known.
        :param circuit: Circuit receiving the site preparation.
        :param counts: Completion-count table indexed by remaining sites and current distance from zero.
        :param layout: Layout of the site being prepared."""
        sign_qubit, zero_flag = circuit.num_qubits - 2, circuit.num_qubits - 1
        self.toggle_zero_flag(circuit, layout)
        if layout.prepared_sites:
            # A step back to zero has just been written as an up step exactly when its excursion ran below zero, so the
            # sign it closed is the preceding site's up qubit, and a flat step there leaves that qubit and the sign zero.
            previous_layout = self.layout_class.at(layout.num_sites, layout.prepared_sites - 1)
            circuit.ccx(zero_flag, previous_layout.site_qubits[0], sign_qubit)
        self.prepare_directions(circuit, counts, layout)
        self.prepare_color(circuit, layout)
        # Leaving zero picks the side of zero to leave for, which is the only sign choice the walk ever makes.
        circuit.append(HGate().control(2), [layout.site_qubits[0], zero_flag, sign_qubit])
        self.toggle_zero_flag(circuit, layout)
        self.update_registers(circuit, layout)
        self.apply_excursion_sign(circuit, layout.site_qubits, sign_qubit)

    def toggle_zero_flag(self, circuit: QuantumCircuit, layout: Layout):
        """Flips the flag marking a walk standing at zero before a site's step, which both computes and uncomputes it.
        The flag tests the counter bits only when the site's fixed height bits permit zero. A Fredkin odd prefix cannot
        stand at zero even when its half-height counter is clear, and an empty counter at an even prefix fixes zero.
        :param circuit: Circuit receiving the flag update.
        :param layout: Layout of the site whose step reads the flag."""
        if layout.prepared_sites & ((1 << layout.height_shift) - 1):
            return
        counter = layout.get_counter_prefix(layout.prepared_sites)
        if counter:
            circuit.append(XGate().control(len(counter), ctrl_state=0), counter + [circuit.num_qubits - 1])
        else:
            circuit.x(circuit.num_qubits - 1)

    @abstractmethod
    def apply_excursion_sign(self, circuit: QuantumCircuit, site_qubits: list[int], sign_qubit: int):
        """Rewrites a site's away and toward steps into the physical up and down steps of its excursion.
        :param circuit: Circuit receiving the rewrite.
        :param site_qubits: Qubits of the site being rewritten.
        :param sign_qubit: Qubit set while the walk runs below zero."""


class AltMotzkinDepthPrep(AltPrep, MotzkinDepthPrep):
    """Prepares an exact 2-colored unconfined Motzkin state while minimizing circuit depth."""
    has_flat_step: ClassVar[bool] = True

    def apply_excursion_sign(self, circuit: QuantumCircuit, site_qubits: list[int], sign_qubit: int):
        """Swaps the away and toward qubits, which is what exchanges up with down below zero and leaves a flat step alone.
        :param circuit: Circuit receiving the swap.
        :param site_qubits: Qubits of the site being rewritten.
        :param sign_qubit: Qubit set while the walk runs below zero."""
        circuit.cswap(sign_qubit, site_qubits[0], site_qubits[1])

    def finalize_registers(self, circuit: QuantumCircuit, layout: Layout):
        """Writes the forced last step in its physical direction and returns the excursion sign to zero.
        :param circuit: Circuit receiving the final operations.
        :param layout: Layout of the site being prepared."""
        super().finalize_registers(circuit, layout)
        # A one-site chain never leaves zero, so its lone flat step belongs to no excursion and signs nothing.
        if layout.num_sites == 1:
            return
        away_qubit, toward_qubit, sign_qubit = layout.site_qubits[0], layout.site_qubits[1], circuit.num_qubits - 2
        # The confined preparation leaves the final distance from zero in the toward qubit, so a zero there marks a walk
        # already back at zero, whose sign belongs to the excursion the preceding site closed.
        previous_layout = self.layout_class.at(layout.num_sites, layout.num_sites - 2)
        circuit.x(toward_qubit)
        circuit.ccx(toward_qubit, previous_layout.site_qubits[0], sign_qubit)
        circuit.x(toward_qubit)
        self.apply_excursion_sign(circuit, layout.site_qubits, sign_qubit)
        # The step just written up is the one closing a below-zero excursion, so it clears the sign it was written from.
        circuit.cx(away_qubit, sign_qubit)


class AltFredkinDepthPrep(AltPrep, FredkinAncillaPrep):
    """Prepares an exact 2-colored unconfined Fredkin state while minimizing circuit depth."""
    has_flat_step: ClassVar[bool] = False

    def apply_excursion_sign(self, circuit: QuantumCircuit, site_qubits: list[int], sign_qubit: int):
        """Flips the lone step qubit below zero, where the away step of a Fredkin site is its physical down step.
        :param circuit: Circuit receiving the flip.
        :param site_qubits: Qubits of the site being rewritten.
        :param sign_qubit: Qubit set while the walk runs below zero."""
        circuit.cx(sign_qubit, site_qubits[0])

    def finalize_registers(self, circuit: QuantumCircuit, layout: Layout):
        """Writes the forced last step in its physical direction and returns the excursion sign to zero.
        A Fredkin site always steps, so the walk stands exactly one away from zero before its last one and takes the step
        back for certain. That step is physically up on a below-zero excursion and down otherwise, which makes the step
        qubit a copy of the sign and so the thing that clears it.
        :param circuit: Circuit receiving the final operations.
        :param layout: Layout of the site being prepared."""
        super().finalize_registers(circuit, layout)
        sign_qubit = circuit.num_qubits - 2
        self.apply_excursion_sign(circuit, layout.site_qubits, sign_qubit)
        circuit.cx(layout.site_qubits[0], sign_qubit)


class AltOneColorMotzkinDepthPrep(AltMotzkinDepthPrep, OneColorMotzkinDepthPrep):
    """Prepares an exact 1-colored unconfined Motzkin state while minimizing circuit depth."""


class AltOneColorFredkinDepthPrep(AltFredkinDepthPrep, OneColorFredkinDepthPrep):
    """Prepares an exact 1-colored unconfined Fredkin state while minimizing circuit depth."""
