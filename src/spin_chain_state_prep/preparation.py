"""Defines the colored-walk state-preparation class hierarchy and its circuit primitives.

The get_motzkin_circuit and get_fredkin_circuit factories dispatch on the optimization target to a
concrete leaf below; every class shares the WalkStatePrep template and the TwoColorPrep color stack,
and the two ancilla-free leaves share the borrowing of BorrowedCounterPrep on top of that:

    WalkStatePrep  (abstract)
    +-- BorrowedCounterPrep  (abstract; counter borrowed from the data qubits, cleared against a stack sentinel)
    +-- TwoColorPrep  (abstract)
        +-- ColoredMotzkinPrep  (abstract; 3 qubits/site)
        |   +-- MotzkinAncillaPrep  (abstract; height counter in a register of its own)
        |   |   +-- MotzkinCXPrep  (target "cx")
        |   |   +-- MotzkinDepthPrep  (target "depth")
        |   +-- MotzkinQubitPrep  (target "qubits"; ancilla-free, + BorrowedCounterPrep)
        +-- ColoredFredkinPrep  (abstract; 2 qubits/site)
            +-- FredkinAncillaPrep  (targets "cx" and "depth", which coincide)
            +-- FredkinQubitPrep  (target "qubits"; ancilla-free, + BorrowedCounterPrep)

Each concrete preparation hands its qubits out through the matching layout below, which owns both the placement and
every query about it, and where the ancilla-free targets again share one class:

    Layout  (abstract)
    +-- BorrowedCounterLayout  (abstract; sentinel slot, and the borrowing of the counter and its carries)
    +-- MotzkinLayout  (3 qubits/site: up, down, color)
    |   +-- MotzkinQubitLayout  (+ BorrowedCounterLayout)
    +-- FredkinLayout  (2 qubits/site: step, color)
        +-- FredkinQubitLayout  (+ BorrowedCounterLayout)"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy import ndarray
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import XGate
from qiskit.quantum_info import Statevector

from spin_chain_state_prep.common import apply_controlled_reversal, apply_uniformly_controlled_ry_full, apply_uniformly_controlled_ry_prefix, \
    controlled_counter_step, rp_cswap

__all__ = ["get_fredkin_circuit", "get_motzkin_circuit"]


def get_motzkin_circuit(num_sites: int, optimization_target: str) -> QuantumCircuit:
    """Builds an exact 2-colored Motzkin state-preparation circuit for an optimization target.
    :param num_sites: Number of spin-2 sites in the Motzkin chain.
    :param optimization_target: Optimization target chosen from qubits, cx, or depth.
    :return: Quantum circuit produced by the corresponding preparation class."""
    return {"qubits": MotzkinQubitPrep(), "cx": MotzkinCXPrep(), "depth": MotzkinDepthPrep()}[optimization_target].prepare(num_sites)


def get_fredkin_circuit(num_sites: int, optimization_target: str) -> QuantumCircuit:
    """Builds an exact 2-colored Fredkin state-preparation circuit for an optimization target.
    :param num_sites: Even number of sites in the Fredkin chain.
    :param optimization_target: Optimization target chosen from qubits, cx, or depth.
    :return: Quantum circuit produced by the corresponding preparation class."""
    # The cx and depth targets coincide for Fredkin, so both resolve to FredkinAncillaPrep.
    return {"qubits": FredkinQubitPrep(), "cx": FredkinAncillaPrep(), "depth": FredkinAncillaPrep()}[optimization_target].prepare(num_sites)


@dataclass
class Layout(ABC):
    """Represents a layout of logical registers within qubits.
    :var num_sites: Number of sites in the walk.
    :var prepared_sites: Number of sites already prepared, which is also the index of the site being prepared now.
    :var site_qubits: Qubits encoding the site being prepared, in the order its family writes them.
    :var stack_qubits: Every color-stack qubit this site's update touches, the top slot first.
    :var height_qubits: Height-counter qubits this site's step works on, in little-endian order.
    :var carry_qubits: Clean qubits the carry chain of that step runs on.
    :var qubits_per_site: Number of qubits one site of the walk family occupies.
    :var height_shift: Number of low height bits the counter leaves out because the walk family fixes them, so that the
        counter holds the height shifted down by that many places."""
    num_sites: int
    prepared_sites: int
    site_qubits: list[int]
    stack_qubits: list[int]
    height_qubits: list[int]
    carry_qubits: list[int]
    qubits_per_site: ClassVar[int]
    height_shift: ClassVar[int] = 0

    @classmethod
    def at(cls, num_sites: int, prepared_sites: int) -> Layout:
        """Hands the qubits of the walk out to the registers one site operates on.
        What neither the site, the stack nor the counter holds in between is where the carry chain of the height step
        goes. A register this site does not use comes back empty.
        :param num_sites: Number of sites in the walk.
        :param prepared_sites: Number of sites already prepared, which is the site the layout is for.
        :return: Layout of the registers that site operates on."""
        site_qubits = list(range(cls.qubits_per_site * prepared_sites, cls.qubits_per_site * (prepared_sites + 1)))
        stack_qubits = cls.get_stack_qubits(num_sites, prepared_sites)
        height_size = cls.get_required_height_size(num_sites, prepared_sites)
        carry_size = cls.get_required_carry_size(height_size)
        free_qubits = list(range(site_qubits[-1] + 1, cls.qubits_per_site * num_sites - len(stack_qubits)))
        height_qubits, carry_qubits = cls.get_height_and_carry_qubits(num_sites, prepared_sites, height_size, carry_size, free_qubits)
        return cls(num_sites, prepared_sites, site_qubits, stack_qubits, height_qubits, carry_qubits)

    @classmethod
    def get_stack_qubits(cls, num_sites: int, prepared_sites: int) -> list[int]:
        """Returns the color-stack qubits the site prepared at that count operates on.
        The stack fills the last data qubits, one slot per unmatched up step, running from the top slot downward. A push
        reaches one slot deeper than the colors standing there while the walk can still climb, so that slot belongs to
        the site as well.
        :param num_sites: Number of sites in the walk.
        :param prepared_sites: Number of sites already prepared.
        :return: Stack qubits, top slot first, empty where the walk can neither have climbed nor climb any further."""
        num_state_qubits = cls.qubits_per_site * num_sites
        stack = [num_state_qubits - 1 - slot for slot in range(cls.get_max_height(num_sites, prepared_sites))]
        if cls.can_still_climb(num_sites, prepared_sites):
            if not stack:
                stack = [num_state_qubits - 1]
            else:
                stack = stack + [stack[-1] - 1]
        return stack

    @classmethod
    def get_required_height_size(cls, num_sites: int, prepared_sites: int) -> int:
        """Returns how many qubits the height counter of the site prepared at that count needs.
        The counter holds the height standing there, and a step reaches one height higher while the walk can still climb,
        so the register covers that height as well. Crossing a power of two is what makes it one qubit wider.
        :param num_sites: Number of sites in the walk.
        :param prepared_sites: Number of sites already prepared.
        :return: Number of counter qubits needed, none while only height zero is reachable."""
        height_bound = cls.get_max_height(num_sites, prepared_sites)
        if cls.can_still_climb(num_sites, prepared_sites):
            height_bound += 1
        return cls.get_counter_size(height_bound)

    @classmethod
    def get_counter_size(cls, height_bound: int) -> int:
        """Returns how many qubits a counter reaching up to the given height occupies.
        :param height_bound: Highest height the counter has to hold.
        :return: Number of counter qubits, none where the family's fixed low bits are all there is to hold."""
        return (height_bound >> cls.height_shift).bit_length()

    def get_counter_prefix(self, prepared_sites: int) -> list[int]:
        """Returns the counter qubits that hold every height reachable at the given count of prepared sites.
        The register is laid out for the site being prepared and only ever shrinks from there, so a step that reaches no
        further than an earlier or later count works on a prefix of it and leaves the qubits above that prefix at zero.
        :param prepared_sites: Number of sites already prepared, at the count whose heights are to be held.
        :return: Counter qubits in little-endian order, empty where no height needs holding."""
        return self.height_qubits[:self.get_counter_size(self.get_max_height(self.num_sites, prepared_sites))]

    @staticmethod
    def get_max_height(num_sites: int, prepared_sites: int) -> int:
        """Returns the highest height the walk can have reached once the given number of sites has been prepared.
        The walk climbs at most one step per site and has to fall back to zero within the sites that remain.
        :param num_sites: Number of sites in the walk.
        :param prepared_sites: Number of sites already prepared.
        :return: Highest height reachable once that many sites have been prepared."""
        return min(prepared_sites, num_sites - prepared_sites)

    @staticmethod
    def can_still_climb(num_sites: int, prepared_sites: int) -> bool:
        """Tells whether the site being prepared can leave the walk higher than it has ever been able to stand.
        A height has to fall back to zero within the sites that remain, so it can only keep growing while the sites left
        outnumber the sites prepared.
        :param num_sites: Number of sites in the walk.
        :param prepared_sites: Number of sites already prepared.
        :return: True while this site's step can raise the reachable height."""
        return 2 * (prepared_sites + 1) <= num_sites

    @staticmethod
    def get_required_carry_size(height_size: int) -> int:
        """Returns how many clean qubits a step over the given counter has to carry through.
        A ripple-carry step computes one carry per counter qubit but the last, and each carry needs a qubit of its own.
        :param height_size: Number of height qubits.
        :return: Number of carry qubits the chain needs, none for a counter of a single qubit."""
        return max(height_size - 1, 0)

    @classmethod
    def get_height_and_carry_qubits(cls, num_sites: int, prepared_sites: int, height_size: int, carry_size: int,
                                    free_qubits: list[int]) -> tuple[list[int], list[int]]:
        """Puts the height counter in the register of its own past the data qubits, and its carries in the free room.
        :param num_sites: Number of sites in the walk.
        :param prepared_sites: Number of sites already prepared.
        :param height_size: Number of height qubits.
        :param carry_size: Number of carry qubits for height updates.
        :param free_qubits: Qubits not taken by data or stack.
        :return: Counter qubits in little-endian order, and the carry qubits their update runs on."""
        height_base = cls.qubits_per_site * num_sites
        return [height_base + bit for bit in range(height_size)], free_qubits[:carry_size]


class BorrowedCounterLayout(Layout, ABC):
    """Lays out a target that keeps no register of its own, marking the height in the stack and borrowing the counter.
    A stack multiplexor costs 2 ** (height + 1) gates where a counter costs O(height), and those gates all land on the
    few stack qubits and serialize there, so a target with no register of its own is still better off with a counter than
    without one. It gets one by borrowing the data qubits of the sites not yet written, which still hold zeros, and by
    marking the same height a second time with a stack sentinel below the colors, which is what lets the counter be
    handed back before those sites are prepared."""

    @classmethod
    def get_stack_qubits(cls, num_sites: int, prepared_sites: int) -> list[int]:
        """Reserves the slot the stack sentinel occupies below the colors.
        The slot is kept clear of the counter at every site, since the counter is borrowed from the room the stack leaves,
        but the sentinel itself only moves in once the counter moves out.
        :param num_sites: Number of sites in the walk.
        :param prepared_sites: Number of sites already prepared.
        :return: Stack qubits, top slot first, the sentinel slot last."""
        stack = super().get_stack_qubits(num_sites, prepared_sites)
        return stack + [stack[-1] - 1]

    @classmethod
    def get_sentinel_site(cls, num_sites: int) -> int:
        """Returns the site that plants the stack sentinel, which is the last one to hold the borrowed counter.
        The sentinel and the counter mark the same height, and only the sentinel outlives the loaned qubits, so it is
        planted where the counter is handed back rather than carried from the start. That saves every site before it a
        slot of shifting, which is the widest part of the stack update. A chain no site can borrow on has no such moment
        and plants the sentinel before the first site instead.
        :param num_sites: Number of sites in the walk.
        :return: Index of the planting site, or -1 where the sentinel is planted before the walk starts."""
        borrowing = [prepared_sites for prepared_sites in range(num_sites - 1) if cls.at(num_sites, prepared_sites).height_qubits]
        return borrowing[-1] if borrowing else -1

    @classmethod
    def has_stack_sentinel(cls, num_sites: int, prepared_sites: int) -> bool:
        """Tells whether the stack the site works on carries the sentinel yet.
        :param num_sites: Number of sites in the walk.
        :param prepared_sites: Number of sites already prepared.
        :return: True from the site after the planting one onward, since the planting site shifts its stack before it."""
        return prepared_sites > cls.get_sentinel_site(num_sites)

    @classmethod
    def get_height_and_carry_qubits(cls, num_sites: int, prepared_sites: int, height_size: int, carry_size: int,
                                    free_qubits: list[int]) -> tuple[list[int], list[int]]:
        """Borrows the counter and its carries from the data qubits of the sites not yet written, while they fit there.
        Taking the lowest free qubits is what lets the counter travel upward as the prepared sites advance, keeping clear
        of the stack that descends from the other end. The band between the two closes as the walk runs out of sites, and
        the carry chain is what stops fitting first: where it no longer does the counter is down to a few qubits and steps
        without carries instead, which buys it several sites more. Only where the counter itself no longer fits does the
        site read its height off the stack sentinel and borrow nothing.
        :param num_sites: Number of sites in the walk.
        :param prepared_sites: Number of sites already prepared.
        :param height_size: Number of height qubits.
        :param carry_size: Number of carry qubits for height updates.
        :param free_qubits: Qubits not taken by data or stack.
        :return: Counter qubits in little-endian order and the carry qubits their update runs on, the carries empty where
            only the counter fits and both empty where neither does."""
        if height_size > len(free_qubits):
            return [], []
        if height_size + carry_size > len(free_qubits):
            return free_qubits[:height_size], []
        return free_qubits[:height_size], free_qubits[height_size : height_size + carry_size]


class MotzkinLayout(Layout):
    """Lays out a 2-colored Motzkin walk, whose site spends three qubits on an up step, a down step and a color.
    A Motzkin site may also stand still, which is why up and down need a qubit each: a flat step leaves both clear."""
    qubits_per_site: ClassVar[int] = 3


class MotzkinQubitLayout(BorrowedCounterLayout, MotzkinLayout):
    """Lays out the ancilla-free Motzkin target, whose three qubits per site keep the counter to within two of the end."""

    @classmethod
    def get_stack_qubits(cls, num_sites: int, prepared_sites: int) -> list[int]:
        """Leaves a one-site chain without the sentinel the longer chains carry.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :param prepared_sites: Number of sites already prepared.
        :return: Stack qubits, top slot first, the sentinel slot last, and none at all on a one-site chain."""
        # A one-site chain never leaves height zero, so it keeps no stack, and no height for a sentinel to mark either.
        if num_sites == 1:
            return []
        return super().get_stack_qubits(num_sites, prepared_sites)


class FredkinLayout(Layout):
    """Lays out a 2-colored Fredkin (Dyck) walk, whose site spends two qubits on its step and a color.
    A Dyck site always steps, so the step qubit carries the direction outright and there is no down step to place. Always
    stepping also fixes the height's parity to the site's, which is why the counter here holds half the height: the bit
    the shift drops is the one the site index already tells."""
    qubits_per_site: ClassVar[int] = 2
    height_shift: ClassVar[int] = 1


class FredkinQubitLayout(BorrowedCounterLayout, FredkinLayout):
    """Lays out the ancilla-free Fredkin target, whose two qubits per site leave a band that closes earlier.
    One qubit less per site than Motzkin is one qubit less per site of room, so the counter is handed back with four
    sites still to prepare rather than one, and those read their heights off the stack sentinel. Halving the height is
    what keeps that from costing much: the register is a bit narrower than the height it tracks, which is room the band
    does not have to hold and a carry the step does not have to make."""


class WalkStatePrep(ABC):
    """Prepares colored walk states through a family- and target-specific template.
    :var layout_class: Layout the target hands its qubits out through, which each concrete target names for itself."""
    layout_class: ClassVar[type[Layout]]

    def prepare(self, num_sites: int) -> QuantumCircuit:
        """Builds the exact preparation circuit of this target, on the qubits its layout asks for.
        :param num_sites: Number of sites in the walk.
        :return: Quantum circuit preparing the exact colored walk state."""
        num_qubits = self.layout_class.qubits_per_site * num_sites + self.get_num_ancillas(num_sites)
        return self.prepare_template(QuantumCircuit(num_qubits), self.build_completion_counts(num_sites))

    def get_num_ancillas(self, num_sites: int) -> int:
        """Returns how many qubits the target keeps past the data qubits of the walk.
        :param num_sites: Number of sites in the walk.
        :return: Number of ancillary qubits, none unless the target keeps a register of its own."""
        return 0

    def prepare_template(self, circuit: QuantumCircuit, counts: list[list[int]]) -> QuantumCircuit:
        """Builds a circuit through the common colored-walk preparation flow.
        :param circuit: Target-sized circuit receiving the preparation.
        :param counts: Completion-count table defining the site count and maximum height.
        :return: Quantum circuit preparing the requested colored walk state."""
        num_sites = len(counts) - 1
        self.initialize_registers(circuit, self.layout_class.at(num_sites, 0))
        for prepared_sites in range(num_sites - 1):
            self.prepare_site(circuit, counts, self.layout_class.at(num_sites, prepared_sites))
        self.finalize_registers(circuit, self.layout_class.at(num_sites, num_sites - 1))
        return circuit

    def initialize_registers(self, circuit: QuantumCircuit, layout: Layout):
        """Leaves work registers in their zero-initialized state.
        :param circuit: Circuit whose work registers remain zero initialized.
        :param layout: Layout of the site being prepared."""

    def prepare_site(self, circuit: QuantumCircuit, counts: list[list[int]], layout: Layout):
        """Prepares one site and updates the walk registers.
        :param circuit: Circuit receiving the site preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param layout: Layout of the site being prepared."""
        self.prepare_directions(circuit, counts, layout)
        self.prepare_color(circuit, layout)
        self.update_registers(circuit, layout)

    @abstractmethod
    def prepare_directions(self, circuit: QuantumCircuit, counts: list[list[int]], layout: Layout):
        """Prepares family-specific direction degrees of freedom for one site.
        :param circuit: Circuit receiving the direction preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param layout: Layout of the site being prepared."""

    @abstractmethod
    def prepare_color(self, circuit: QuantumCircuit, layout: Layout):
        """Prepares family-specific color degrees of freedom for one site.
        :param circuit: Circuit receiving the color preparation.
        :param layout: Layout of the site being prepared."""

    @abstractmethod
    def update_registers(self, circuit: QuantumCircuit, layout: Layout):
        """Updates family-specific height and color-stack registers.
        :param circuit: Circuit receiving the register update.
        :param layout: Layout of the site being prepared."""

    @abstractmethod
    def finalize_registers(self, circuit: QuantumCircuit, layout: Layout):
        """Finalizes the last site and cleans family-specific work registers.
        :param circuit: Circuit receiving the final operations.
        :param num_sites: Number of sites in the walk.
        :param layout: Layout of the site being prepared."""

    @staticmethod
    def prepare_walk_state_info(circuit: QuantumCircuit, target_indices: list[int] = None) -> dict[str, int | float]:
        """Transpiles a walk circuit and optionally verifies its statevector.
        :param circuit: State-preparation circuit whose transpiled resources are measured.
        :param target_indices: Target basis indices of the uniform superposition, or None to skip verification.
        :return: Transpiled CX count and depth, plus fidelity and leakage when verifying."""
        transpiled_circuit = transpile(circuit, basis_gates=["cx", "rz", "sx", "x"], optimization_level=3)
        info = {"qubits": circuit.num_qubits, "cx": transpiled_circuit.count_ops().get("cx", 0), "depth": transpiled_circuit.depth()}
        if target_indices is not None:
            indices = np.array(target_indices, dtype=int)
            target_state = np.zeros(2 ** circuit.num_qubits, dtype=float)
            target_state[indices] = 1 / np.sqrt(len(indices))
            state = Statevector(transpiled_circuit).data
            info["fidelity"] = abs(np.conj(state) @ target_state) ** 2
            info["leak"] = 1 - float(np.sum(np.abs(state[indices]) ** 2))
        return info


class TwoColorPrep(WalkStatePrep, ABC):
    """Provides the up-step angle shared by both walk families."""

    @staticmethod
    def up_step_angle(counts: list[list[int]], sites_left: int, height: int) -> float:
        """Computes the Ry angle encoding the conditional probability of a two-color up step.
        :param counts: Walk completion-count table indexed by remaining sites and current height.
        :param sites_left: Remaining sites, including the current one.
        :param height: Current walk height.
        :return: Rotation angle encoding the up-step probability, or zero when the height is unreachable."""
        if counts[sites_left][height] == 0:
            return 0
        return 2 * np.arcsin(np.sqrt(2 * counts[sites_left - 1][height + 1] / counts[sites_left][height]))


class BorrowedCounterPrep(WalkStatePrep, ABC):
    """Prepares a walk state on its data qubits alone, borrowing the height counter of its ancillary sibling.
    Reading a height out of the packed color stack costs a multiplexor over the whole stack window, which widens with the
    chain. A target with no register of its own avoids that by borrowing the binary counter of its family from the data
    qubits of the sites not yet prepared, which are still zero. The counter travels upward as those sites are written,
    and where the band it travels in closes it is returned to zero against the stack sentinel, leaving the sites past
    that to read their heights off the stack. Each family supplies the counter's own update, its stack update and the
    rotations either register drives; what is shared here is the borrowing itself."""

    def initialize_registers(self, circuit: QuantumCircuit, layout: Layout):
        """Plants the stack sentinel at height zero on a chain that never borrows the counter.
        Every other chain plants it at the site that hands the counter back, which is what keeps the sites before that
        from shifting a slot they have nothing in yet.
        :param circuit: Circuit receiving the initialization.
        :param layout: Layout of the site being prepared."""
        # A one-site Motzkin chain never leaves height zero, so it keeps no stack and needs no sentinel to mark it.
        if layout.stack_qubits and self.layout_class.get_sentinel_site(layout.num_sites) < 0:
            circuit.x(layout.stack_qubits[0])

    def prepare_site(self, circuit: QuantumCircuit, counts: list[list[int]], layout: Layout):
        """Carries the borrowed counter into the slots this site lends it, then prepares the site.
        The counter arrives wide enough for every step the site takes, so from here on the site is prepared exactly as the
        ancilla targets prepare theirs. The first site has nothing to carry, since no height is reachable before it.
        :param circuit: Circuit receiving the site preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param layout: Layout of the site being prepared."""
        if layout.prepared_sites > 0 and layout.height_qubits:
            # Each qubit moves onto the clean slot one site higher, which costs two CX rather than a full swap because the
            # destination is known to be zero. Highest first, so a move never lands on a slot still waiting to be carried.
            previous_qubits = self.layout_class.at(layout.num_sites, layout.prepared_sites - 1).height_qubits
            for source, target in reversed(list(zip(previous_qubits, layout.height_qubits))):
                circuit.cx(source, target)
                circuit.cx(target, source)
        super().prepare_site(circuit, counts, layout)

    def update_registers(self, circuit: QuantumCircuit, layout: Layout):
        """Updates the borrowed counter where the site holds one and the stack always, then hands the counter back at the
        last site the layout lends it to, planting the sentinel it is cleared against on the way out.
        :param circuit: Circuit receiving the register update.
        :param layout: Layout of the site being prepared."""
        if layout.height_qubits:
            self.update_height(circuit, layout)
        self.update_stack(circuit, layout)
        if layout.prepared_sites == self.layout_class.get_sentinel_site(layout.num_sites):
            self.plant_stack_sentinel(circuit, layout)
            self.clear_borrowed_height(circuit, layout)

    @abstractmethod
    def update_stack(self, circuit: QuantumCircuit, layout: Layout):
        """Applies the stack update of this target, over the colors alone until the sentinel joins them.
        :param circuit: Circuit receiving the stack update.
        :param layout: Layout of the site being prepared."""

    def plant_stack_sentinel(self, circuit: QuantumCircuit, layout: Layout):
        """Marks the height the counter holds in the stack slot just above the colors.
        Nothing has ever been written above the colors, so whatever height the walk stands at, the slot the sentinel
        belongs in is clean. Writing it from the counter costs one gate per value the counter can hold and leaves the two
        registers holding that height twice over, which is what the teardown needs to clear one against the other.
        :param circuit: Circuit receiving the sentinel.
        :param layout: Layout of the site being prepared."""
        max_height = layout.get_max_height(layout.num_sites, layout.prepared_sites + 1)
        counter = layout.get_counter_prefix(layout.prepared_sites + 1)
        # The bits the counter leaves out are the ones the family fixes, and the site index is what they come back from.
        fixed_bits = (layout.prepared_sites + 1) & ((1 << layout.height_shift) - 1)
        for value in range((max_height >> layout.height_shift) + 1):
            height = value << layout.height_shift | fixed_bits
            if height <= max_height:
                circuit.append(XGate().control(len(counter), ctrl_state=value), counter + [layout.stack_qubits[height]])

    def clear_borrowed_height(self, circuit: QuantumCircuit, layout: Layout):
        """Returns the borrowed counter to zero, releasing the loaned qubits to be prepared as ordinary sites.
        The counter and the stack sentinel hold the same height twice over, so the stack can XOR that height back out of
        the counter. What the stack answers cheaply is not where the sentinel stands, which no single qubit tells, but
        whether it stands at or above a given slot: every slot past the sentinel is zero, so the height reaches a slot
        exactly when the slots from there up are not all zero, which is one control pattern over the stack and needs no
        room of its own. A counter qubit holds the parity of the height divided by its place value, which counts the
        multiples of that place value the height reaches, so one such pattern per multiple clears the qubit. A family that
        fixes the lowest height bits keeps none of them in the counter, which lifts every place value and leaves the
        teardown that many fewer patterns to lay down.
        :param circuit: Circuit receiving the counter teardown.
        :param layout: Layout of the site being prepared."""
        # The teardown runs after this site's update, so the sentinel has settled into the stack this site leaves behind.
        max_height = layout.get_max_height(layout.num_sites, layout.prepared_sites + 1)
        stack_window = layout.stack_qubits[:max_height + 1]
        for bit, height_qubit in enumerate(layout.height_qubits):
            place = bit + layout.height_shift
            thresholds = [multiple << place for multiple in range(1, (max_height >> place) + 1)]
            # A pattern of zeros fires below its slot rather than at or above it, flipping the qubit once for every slot
            # the height does not reach, which is the complement of what it should count and an odd count has to undo.
            if len(thresholds) % 2:
                circuit.x(height_qubit)
            for threshold in thresholds:
                circuit.append(XGate().control(max_height + 1 - threshold, ctrl_state=0), stack_window[threshold:] + [height_qubit])


class ColoredMotzkinPrep(TwoColorPrep, ABC):
    """Prepares 2-colored Motzkin states through a target-specific template."""

    def prepare_color(self, circuit: QuantumCircuit, layout: MotzkinLayout):
        """Prepares the binary color qubit for a Motzkin up step.
        :param circuit: Circuit receiving the color preparation.
        :param layout: Layout of the site being prepared."""
        up_qubit, _, color_qubit = layout.site_qubits
        circuit.ch(up_qubit, color_qubit)

    @staticmethod
    def target_indices(num_sites: int) -> list[int]:
        """Returns little-endian basis indices of all 2-colored Motzkin words in the shared 3-qubit site encoding.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :return: Basis indices whose encoded words are balanced and color matched."""
        def record(pos: int, stack: list[int], idx: int):
            """Adds valid encoded Motzkin words through a depth-first traversal.
            :param pos: Index of the next site to encode.
            :param stack: Colors of unmatched up steps in traversal order.
            :param idx: Little-endian basis index encoded so far."""
            if pos == num_sites:
                if not stack:
                    indices.append(idx)
                return
            if len(stack) > num_sites - pos:
                return
            bit = 3 * pos
            record(pos + 1, stack, idx)
            for color in (0, 1):
                stack.append(color)
                record(pos + 1, stack, idx | (1 << bit) | (color << (bit + 2)))
                stack.pop()
            if stack:
                color = stack.pop()
                record(pos + 1, stack, idx | (1 << (bit + 1)) | (color << (bit + 2)))
                stack.append(color)

        indices = []
        record(0, [], 0)
        return indices

    @staticmethod
    def build_completion_counts(num_sites: int) -> list[list[int]]:
        """Builds counts[sites_left][height] for 2-colored Motzkin completions.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :return: Completion-count table indexed by remaining sites and current height."""
        max_height = num_sites // 2
        counts = [[0] * (max_height + 2) for _ in range(num_sites + 1)]
        counts[0][0] = 1
        for sites_left in range(1, num_sites + 1):
            for height in range(max_height + 1):
                counts[sites_left][height] = counts[sites_left - 1][height] + 2 * counts[sites_left - 1][height + 1]
                if height:
                    counts[sites_left][height] += counts[sites_left - 1][height - 1]
        return counts

    @staticmethod
    def down_step_angle(counts: list[list[int]], sites_left: int, height: int) -> float:
        """Computes the Ry angle encoding a Motzkin down step conditioned on not taking an up step.
        :param counts: Motzkin completion-count table.
        :param sites_left: Remaining sites, including the current one.
        :param height: Current bracket height.
        :return: Rotation angle encoding the conditional down-step probability, or zero at height zero, where no down step exists."""
        if height == 0:
            return 0
        total = counts[sites_left - 1][height] + counts[sites_left - 1][height - 1]
        return 2 * np.arcsin(np.sqrt(counts[sites_left - 1][height - 1] / total))

    def prepare_directions(self, circuit: QuantumCircuit, counts: list[list[int]], layout: MotzkinLayout):
        """Builds reachable-height angle tables and delegates their target-specific synthesis.
        :param circuit: Circuit receiving the direction preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param layout: Layout of the site being prepared."""
        current_max_height = layout.get_max_height(layout.num_sites, layout.prepared_sites)
        sites_left = layout.num_sites - layout.prepared_sites
        up_angles = np.array([self.up_step_angle(counts, sites_left, height) for height in range(current_max_height + 1)])
        down_angles = np.array([self.down_step_angle(counts, sites_left, height) for height in range(current_max_height + 1)])
        self.apply_height_rotations(circuit, up_angles, down_angles, layout)

    def apply_height_rotations(self, circuit: QuantumCircuit, up_angles: ndarray[float], down_angles: ndarray[float],
                               layout: MotzkinLayout):
        """Synthesizes branch rotations controlled by a binary height register, conditioning the down step on a half-angle CX sandwich.
        :param circuit: Circuit receiving the rotations.
        :param up_angles: Up-step angles indexed by each reachable height.
        :param down_angles: Conditional down-step angles indexed by each reachable height.
        :param layout: Layout of the site being prepared."""
        up_qubit, down_qubit, _ = layout.site_qubits
        height_qubits = layout.get_counter_prefix(layout.prepared_sites)
        apply_uniformly_controlled_ry_prefix(circuit, up_angles, height_qubits, up_qubit)
        if down_angles.size <= 1:
            return
        half_down_angles = down_angles / 2
        apply_uniformly_controlled_ry_prefix(circuit, half_down_angles, height_qubits, down_qubit)
        circuit.cx(up_qubit, down_qubit)
        apply_uniformly_controlled_ry_prefix(circuit, half_down_angles, height_qubits, down_qubit)
        circuit.cx(up_qubit, down_qubit)

    def update_height(self, circuit: QuantumCircuit, layout: MotzkinLayout):
        """Updates the binary height counter by +1 on an up step and -1 on a down step.
        One carry chain serves both directions: complementing the counter around an increment turns it into a decrement,
        so the bits are complemented on a down step, incremented if either step was taken, and complemented back.
        :param circuit: Circuit receiving the counter update.
        :param layout: Layout of the site being prepared."""
        up_qubit, down_qubit, _ = layout.site_qubits
        height_qubits = layout.height_qubits
        for qubit in height_qubits:
            circuit.cx(down_qubit, qubit)
        circuit.cx(up_qubit, down_qubit)
        controlled_counter_step(circuit, down_qubit, height_qubits, layout.carry_qubits)
        circuit.cx(up_qubit, down_qubit)
        for qubit in height_qubits:
            circuit.cx(down_qubit, qubit)

    @staticmethod
    def apply_stack_reversals(circuit: QuantumCircuit, layout: MotzkinLayout, stack_qubits: list[int]):
        """Pushes or pops one color through merged reversal layers over a stack window.
        One reversal of the whole window serves push and pop alike. Reversing the window once more without its top then
        completes a push, which leaves the top clear for the color, and reversing it together with the color qubit
        completes a pop. The color is written before the pop, while only a site stepping up holds one, so the write needs
        no control of its own.
        :param circuit: Circuit receiving the stack update.
        :param layout: Layout of the site being prepared.
        :param stack_qubits: Stack window, top slot first, deep enough for every slot either direction moves."""
        up_qubit, down_qubit, color_qubit = layout.site_qubits
        # The shared reversal is controlled on the site taking any step, which the down qubit holds while up is XORed into it.
        circuit.cx(up_qubit, down_qubit)
        apply_controlled_reversal(circuit, down_qubit, stack_qubits)
        circuit.cx(up_qubit, down_qubit)
        apply_controlled_reversal(circuit, up_qubit, stack_qubits[1:])
        circuit.cx(color_qubit, stack_qubits[0])
        apply_controlled_reversal(circuit, down_qubit, [color_qubit] + stack_qubits)


class MotzkinAncillaPrep(ColoredMotzkinPrep, ABC):
    """Shares the binary height-counter and branch-rotation implementations used by ancillary preparations."""
    layout_class: ClassVar[type[Layout]] = MotzkinLayout

    def get_num_ancillas(self, num_sites: int) -> int:
        """Returns the width of the height-counter register this target keeps of its own.
        The counter holds the highest height the chain can reach, which is half its length.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :return: Number of ancillary qubits the counter occupies."""
        return (num_sites // 2).bit_length()

    def update_registers(self, circuit: QuantumCircuit, layout: MotzkinLayout):
        """Updates the binary height counter and target-specific color stack.
        :param circuit: Circuit receiving the register update.
        :param layout: Layout of the site being prepared."""
        self.update_height(circuit, layout)
        self.update_stack(circuit, layout)

    @abstractmethod
    def update_stack(self, circuit: QuantumCircuit, layout: MotzkinLayout):
        """Applies the target-specific color-stack update for one site.
        :param circuit: Circuit receiving the stack update.
        :param layout: Layout of the site being prepared."""

    def finalize_registers(self, circuit: QuantumCircuit, layout: MotzkinLayout):
        """Writes the final forced down step and returns the height counter to zero.
        :param circuit: Circuit receiving the final operations.
        :param layout: Layout of the site being prepared."""
        # A one-site chain never leaves height zero, so it carries no counter, nothing to do.
        if layout.num_sites == 1:
            return
        # Otherwise, one site is left, so the counter is down to the single bit.
        height_qubit, down_qubit = layout.height_qubits[0], layout.site_qubits[1]
        circuit.cx(height_qubit, down_qubit)
        circuit.cx(down_qubit, height_qubit)


class MotzkinQubitPrep(BorrowedCounterPrep, ColoredMotzkinPrep):
    """Prepares colored Motzkin states with no ancillary qubits, on the counter MotzkinAncillaPrep keeps a register for.
    Three qubits per site leave room enough that the band closes only two sites from the end, where the counter writes
    the height it holds into the stack as a sentinel and is cleared against it, leaving the single site before the forced
    last step to read its height off the stack."""
    layout_class: ClassVar[type[Layout]] = MotzkinQubitLayout

    def prepare_directions(self, circuit: QuantumCircuit, counts: list[list[int]], layout: MotzkinLayout):
        """Prepares branch amplitudes from the borrowed height counter, or from the sentinel stack once the counter is gone.
        :param circuit: Circuit receiving the direction preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param layout: Layout of the site being prepared."""
        if not self.layout_class.has_stack_sentinel(layout.num_sites, layout.prepared_sites):
            super().prepare_directions(circuit, counts, layout)
            return
        sites_left = layout.num_sites - layout.prepared_sites
        current_max_height = layout.get_max_height(layout.num_sites, layout.prepared_sites)
        up_qubit, down_qubit, _ = layout.site_qubits
        stack_window = layout.stack_qubits[:current_max_height + 1]
        up_angles = np.zeros(2 ** len(stack_window))
        down_angles = np.zeros(2 ** (len(stack_window) + 1))
        # The angles see the height alone, which the sentinel encodes as the index of the leading 1, so every stack
        # value in [2 ** height, 2 ** (height + 1)) shares one angle. The down table leaves its upper half, where
        # the up qubit is set, at zero, since a down step is conditioned on no up step being taken.
        for height in range(current_max_height + 1):
            up_angles[2 ** height : 2 ** (height + 1)] = self.up_step_angle(counts, sites_left, height)
            down_angles[2 ** height : 2 ** (height + 1)] = self.down_step_angle(counts, sites_left, height)
        apply_uniformly_controlled_ry_full(circuit, up_angles, stack_window, up_qubit)
        apply_uniformly_controlled_ry_full(circuit, down_angles, stack_window + [up_qubit], down_qubit)

    def update_stack(self, circuit: QuantumCircuit, layout: MotzkinLayout):
        """Pushes or pops one color through the merged reversals of MotzkinDepthPrep, which keep the circuit shallowest
        among the updates that need no qubits of their own, carrying the sentinel once it has joined the colors.
        Until then the slot reserved for the sentinel stays clear and out of the window, which saves every site before
        the planting one a slot of reversing.
        :param circuit: Circuit receiving the stack update.
        :param layout: Layout of the site being prepared."""
        sentinel_slot = self.layout_class.has_stack_sentinel(layout.num_sites, layout.prepared_sites)
        self.apply_stack_reversals(circuit, layout, layout.stack_qubits if sentinel_slot else layout.stack_qubits[:-1])

    def finalize_registers(self, circuit: QuantumCircuit, layout: MotzkinLayout):
        """Converts the final sentinel encoding into the forced last site.
        :param circuit: Circuit receiving the final operations.
        :param layout: Layout of the site being prepared."""
        # A one-site chain planted no sentinel, and its lone flat step is what the zeroed data qubits already encode.
        if layout.num_sites == 1:
            return
        _, down_qubit, color_qubit = layout.site_qubits
        circuit.x(down_qubit)
        circuit.cx(down_qubit, color_qubit)
        circuit.x(down_qubit)


class MotzkinCXPrep(MotzkinAncillaPrep):
    """Prepares an exact colored Motzkin state while minimizing CX count."""

    def update_stack(self, circuit: QuantumCircuit, layout: MotzkinLayout):
        """Pushes or pops one color with CX-efficient relative-phase gates.
        :param circuit: Circuit receiving the stack update.
        :param layout: Layout of the site being prepared."""
        up_qubit, down_qubit, color_qubit = layout.site_qubits
        left_height = layout.get_max_height(layout.num_sites, layout.prepared_sites + 1)
        self.push_color_stack(circuit, up_qubit, color_qubit, layout.stack_qubits[:left_height])
        self.pop_color_stack(circuit, down_qubit, color_qubit,
                             layout.stack_qubits[:layout.get_max_height(layout.num_sites, layout.prepared_sites)])

    def push_color_stack(self, circuit: QuantumCircuit, control: int, color_qubit: int, stack_qubits: list[int]):
        """Pushes a binary color onto a packed stack, shifting it through relative-phase swaps and writing the color with a CX.
        The push runs before the pop, while only a site stepping up holds a color, so the write needs no control of its own.
        :param circuit: Circuit receiving the push.
        :param control: Qubit enabling the shift.
        :param color_qubit: Qubit whose color is copied to the stack top.
        :param stack_qubits: Stack qubits with the top first."""
        for index in range(len(stack_qubits) - 2, -1, -1):
            rp_cswap(circuit, control, stack_qubits[index], stack_qubits[index + 1])
        circuit.cx(color_qubit, stack_qubits[0])

    def pop_color_stack(self, circuit: QuantumCircuit, control: int, color_qubit: int, stack_qubits: list[int]):
        """Pops a binary color from a packed stack through relative-phase gates, leaving an empty stack untouched.
        :param circuit: Circuit receiving the pop.
        :param control: Qubit enabling the pop.
        :param color_qubit: Qubit receiving the top color.
        :param stack_qubits: Stack qubits with the top first, empty where the walk cannot yet have climbed."""
        if not stack_qubits:
            return
        rp_cswap(circuit, control, stack_qubits[0], color_qubit)
        for index in range(len(stack_qubits) - 1):
            rp_cswap(circuit, control, stack_qubits[index], stack_qubits[index + 1])


class MotzkinDepthPrep(MotzkinAncillaPrep):
    """Prepares an exact colored Motzkin state while minimizing circuit depth."""

    def update_stack(self, circuit: QuantumCircuit, layout: MotzkinLayout):
        """Applies merged reversal layers for both possible stack directions, over every slot either direction touches.
        :param circuit: Circuit receiving the stack update.
        :param layout: Layout of the site being prepared."""
        self.apply_stack_reversals(circuit, layout, layout.stack_qubits)


class ColoredFredkinPrep(TwoColorPrep, ABC):
    """Prepares 2-colored Fredkin (Dyck) states through a target-specific template."""

    def prepare(self, num_sites: int) -> QuantumCircuit:
        """Builds the exact preparation circuit of a Dyck chain, whose length has to be even.
        A Dyck site always steps, so a walk that ends where it started takes as many down steps as up ones.
        :param num_sites: Even number of sites in the Fredkin chain.
        :return: Quantum circuit preparing the exact colored Fredkin state."""
        assert num_sites >= 2 and num_sites % 2 == 0, "Fredkin words exist only for even num_sites"
        return super().prepare(num_sites)

    def prepare_color(self, circuit: QuantumCircuit, layout: FredkinLayout):
        """Prepares the binary color qubit for a Fredkin up step.
        :param circuit: Circuit receiving the color preparation.
        :param layout: Layout of the site being prepared."""
        up_qubit, color_qubit = layout.site_qubits
        circuit.ch(up_qubit, color_qubit)

    def prepare_directions(self, circuit: QuantumCircuit, counts: list[list[int]], layout: FredkinLayout):
        """Builds the reachable up-step angle table and delegates its target-specific synthesis.
        :param circuit: Circuit receiving the direction preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param layout: Layout of the site being prepared."""
        current_max_height = layout.get_max_height(layout.num_sites, layout.prepared_sites)
        sites_left = layout.num_sites - layout.prepared_sites
        up_angles = np.array([self.up_step_angle(counts, sites_left, height) for height in range(current_max_height + 1)])
        self.apply_height_rotations(circuit, up_angles, layout)

    def apply_height_rotations(self, circuit: QuantumCircuit, up_angles: ndarray[float],
                               layout: FredkinLayout):
        """Synthesizes the up-step rotation with a prefix multiplexor over the parity-strided reachable heights.
        The heights the site can stand at are those of its own parity, so every second angle of the table is dead and the
        counter that selects between the live ones is exactly the half height it holds.
        :param circuit: Circuit receiving the rotation.
        :param up_angles: Up-step angles indexed by each reachable height.
        :param layout: Layout of the site being prepared."""
        standing_height = layout.get_counter_prefix(layout.prepared_sites)
        apply_uniformly_controlled_ry_prefix(circuit, up_angles[layout.prepared_sites % 2::2], standing_height, layout.site_qubits[0])

    def update_height(self, circuit: QuantumCircuit, layout: FredkinLayout):
        """Steps the half-height counter, which one of the two directions leaves alone at any given site.
        Halving the height halves the step as well: from an even height an up step lands on an odd one and leaves the half
        height untouched, where a down step takes it down one, and from an odd height it is the other way round. The site
        index says which case this is, so one conditional step per site does what a full-height counter needs two for.
        :param circuit: Circuit receiving the height update.
        :param layout: Layout of the site being prepared."""
        up_qubit, _ = layout.site_qubits
        if layout.prepared_sites % 2:
            controlled_counter_step(circuit, up_qubit, layout.get_counter_prefix(layout.prepared_sites + 1), layout.carry_qubits, 1)
            return
        # A walk standing at height zero has no down step to take, so the decrement cannot run the counter below zero.
        circuit.x(up_qubit)
        controlled_counter_step(circuit, up_qubit, layout.get_counter_prefix(layout.prepared_sites), layout.carry_qubits, -1)
        circuit.x(up_qubit)

    @staticmethod
    def apply_stack_reversals(circuit: QuantumCircuit, layout: FredkinLayout, stack_qubits: list[int], controlled_write: bool = False):
        """Pushes one color on an up step and pops one on a down step through merged reversal layers over a stack window.
        A Fredkin site always steps, so the reversal of the whole window that push and pop share needs no control.
        Reversing the window once more without its top then completes a push, which leaves the top clear for the color,
        and reversing it together with the color qubit completes a pop. The color is written before the pop, while a site
        stepping down normally holds no color yet, so the write needs no control of its own.
        :param circuit: Circuit receiving the stack update.
        :param layout: Layout of the site being prepared.
        :param stack_qubits: Stack window, top slot first, deep enough for every slot either direction moves.
        :param controlled_write: Whether the write needs the up control after all, because a site stepping down holds
            something other than zero on its color qubit."""
        up_qubit, color_qubit = layout.site_qubits
        for index in range(len(stack_qubits) // 2):
            circuit.swap(stack_qubits[index], stack_qubits[-1 - index])
        apply_controlled_reversal(circuit, up_qubit, stack_qubits[1:])
        if controlled_write:
            circuit.ccx(up_qubit, color_qubit, stack_qubits[0])
        else:
            circuit.cx(color_qubit, stack_qubits[0])
        circuit.x(up_qubit)
        apply_controlled_reversal(circuit, up_qubit, [color_qubit] + stack_qubits)
        circuit.x(up_qubit)

    @staticmethod
    def build_completion_counts(num_sites: int) -> list[list[int]]:
        """Builds counts[sites_left][height] for 2-colored Dyck completions.
        :param num_sites: Number of sites in the Fredkin chain.
        :return: Completion-count table indexed by remaining sites and current height."""
        max_height = num_sites // 2
        counts = [[0] * (max_height + 2) for _ in range(num_sites + 1)]
        counts[0][0] = 1
        for sites_left in range(1, num_sites + 1):
            for height in range(max_height + 1):
                counts[sites_left][height] = 2 * counts[sites_left - 1][height + 1]
                if height:
                    counts[sites_left][height] += counts[sites_left - 1][height - 1]
        return counts

    @staticmethod
    def target_indices(num_sites: int) -> list[int]:
        """Returns little-endian basis indices of all 2-colored Fredkin words.
        :param num_sites: Number of sites in the Fredkin chain.
        :return: Basis indices whose encoded Dyck words are balanced and color matched."""
        def record(pos: int, stack: list[int], index: int):
            """Adds valid encoded Fredkin words through a depth-first traversal.
            :param pos: Index of the next site to encode.
            :param stack: Colors of unmatched up steps in traversal order.
            :param index: Little-endian basis index encoded so far."""
            if pos == num_sites:
                if not stack:
                    indices.append(index)
                return
            if len(stack) > num_sites - pos:
                return
            bit = 2 * pos
            for color in (0, 1):
                stack.append(color)
                record(pos + 1, stack, index | (1 << bit) | (color << (bit + 1)))
                stack.pop()
            if stack:
                color = stack.pop()
                record(pos + 1, stack, index | (color << (bit + 1)))
                stack.append(color)

        indices = []
        record(0, [], 0)
        return indices


class FredkinAncillaPrep(ColoredFredkinPrep):
    """Prepares an exact colored Fredkin state with a binary height counter, minimizing CX and depth together.
    A Dyck walk steps at every site, so the merged-reversal stack and prefix multiplexor are simultaneously CX- and
    depth-optimal; the cx and depth targets therefore coincide and both resolve to this class."""
    layout_class: ClassVar[type[Layout]] = FredkinLayout

    def get_num_ancillas(self, num_sites: int) -> int:
        """Returns the width of the height-counter register this target keeps of its own.
        The register is widest at the middle of the chain, where the reachable height is, and holds half of that height
        because the other half is the site index's parity.
        :param num_sites: Even number of sites in the Fredkin chain.
        :return: Number of ancillary qubits the counter occupies."""
        return self.layout_class.get_required_height_size(num_sites, num_sites // 2)

    def update_registers(self, circuit: QuantumCircuit, layout: FredkinLayout):
        """Updates the binary height counter and target-specific color stack.
        :param circuit: Circuit receiving the register update.
        :param layout: Layout of the site being prepared."""
        self.update_height(circuit, layout)
        self.update_stack(circuit, layout)

    def update_stack(self, circuit: QuantumCircuit, layout: FredkinLayout):
        """Pushes one color on an up step and pops one on a down step through merged reversal layers, over every slot
        either direction touches.
        :param circuit: Circuit receiving the stack update.
        :param layout: Layout of the site being prepared."""
        self.apply_stack_reversals(circuit, layout, layout.stack_qubits)

    def finalize_registers(self, circuit: QuantumCircuit, layout: FredkinLayout):
        """Leaves the counter alone, which the last step has already brought back to zero.
        The walk ends one step above zero, and a half-height counter reads that last height as zero, so the register the
        second-to-last site steps is emptied by that step rather than by anything left to do here.
        :param circuit: Circuit receiving no final operation.
        :param layout: Layout of the site being prepared."""


class FredkinQubitPrep(BorrowedCounterPrep, ColoredFredkinPrep):
    """Prepares colored Fredkin states with no ancillary qubits, on the counter FredkinAncillaPrep keeps a register for.
    Two qubits per site leave a band about half as wide as the Motzkin one, so the counter is handed back with four sites
    still to prepare rather than one. Those four read their heights off the stack sentinel, over windows of five slots at
    the widest, which is what keeps the multiplexor they use out of the exponential range the whole chain used to sit in."""
    layout_class: ClassVar[type[Layout]] = FredkinQubitLayout

    def prepare_directions(self, circuit: QuantumCircuit, counts: list[list[int]], layout: FredkinLayout):
        """Prepares the up-step amplitude from the borrowed counter, or off the sentinel stack once the counter is gone.
        :param circuit: Circuit receiving the direction preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param layout: Layout of the site being prepared."""
        if not self.layout_class.has_stack_sentinel(layout.num_sites, layout.prepared_sites):
            super().prepare_directions(circuit, counts, layout)
            return
        current_max_height = layout.get_max_height(layout.num_sites, layout.prepared_sites)
        sites_left = layout.num_sites - layout.prepared_sites
        up_qubit, _ = layout.site_qubits
        # Every site that gets here is past the teardown, with at most four sites left to fall through, so this
        # multiplexes over a window of five slots at the widest rather than half the chain.
        stack_window = layout.stack_qubits[:current_max_height + 1]
        up_angles = np.zeros(2 ** len(stack_window))
        # The angle sees the height alone, which the sentinel encodes as the index of the leading 1, so every stack value
        # in [2 ** height, 2 ** (height + 1)) shares one angle.
        for height in range(current_max_height + 1):
            up_angles[2 ** height : 2 ** (height + 1)] = self.up_step_angle(counts, sites_left, height)
        apply_uniformly_controlled_ry_full(circuit, up_angles, stack_window, up_qubit)

    def update_stack(self, circuit: QuantumCircuit, layout: FredkinLayout):
        """Pushes one color on an up step and pops one on a down step through the merged reversals of FredkinAncillaPrep,
        which keep the circuit shallowest among the updates that need no qubits of their own, carrying the sentinel once it
        has joined the colors.
        Until then the slot reserved for the sentinel stays clear and out of the window, which saves every site before the
        planting one a slot of reversing. At the second-to-last site, a stack two colors high keeps its sentinel on the
        site's own color qubit, which the pop passes through anyway, so the window leaves that qubit out, and the color
        write takes the up control back, a site stepping down holding the sentinel there rather than a clear color.
        :param circuit: Circuit receiving the stack update.
        :param layout: Layout of the site being prepared."""
        color_qubit = layout.site_qubits[1]
        sentinel_slot = self.layout_class.has_stack_sentinel(layout.num_sites, layout.prepared_sites)
        stack_qubits = layout.stack_qubits if sentinel_slot else layout.stack_qubits[:-1]
        self.apply_stack_reversals(circuit, layout, [qubit for qubit in stack_qubits if qubit != color_qubit], color_qubit in stack_qubits)

    def finalize_registers(self, circuit: QuantumCircuit, layout: FredkinLayout):
        """Converts the final sentinel encoding into the forced last down step.
        :param circuit: Circuit receiving the final operations.
        :param layout: Layout of the site being prepared."""
        circuit.x(layout.site_qubits[0])
