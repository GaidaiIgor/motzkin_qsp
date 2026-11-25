"""Defines the Hatem state, a height-constrained spin-1 chain whose second half closes the first one back to zero.

The chain is cut in two equal halves. The left half is free: any sequence of up, flat and down steps whose running
height never goes negative, ending wherever it likes. The right half is not free at all, being read off the left one by
the closure map that reverses it and turns every step around, so that whatever the left half climbed the right half
gives back and the chain ends where it started. That map alone would pair the two halves site by site, which is what
makes the state carry as much entanglement across the middle as a chain of this width can hold.

What loosens that pairing is the flat steps. A flat step of the closure may exchange places with the step that follows
it, independently of every other, and the word this produces is a walk of the same shape displaced by one site, so it
is still a walk of the state. Two such exchanges can never collide: an exchange needs a flat step followed by a moving
one, so the position after it holds a moving step and cannot begin an exchange of its own. Each keeps the height
non-negative for the same reason, an exchange leaving every height along the walk untouched but the one standing
between the two steps, which becomes a height the walk already passed through. So the closures of one left half number
two to the power of its exchangeable flat steps, all of them distinct, and the state is the equal-amplitude
superposition of every left half paired with every closure it admits.

The preparation writes the chain straight through, one site after another, each site settled where it stands. The left
half goes down as any walk of this family does, on a binary height counter, with one addition: a site is worth twice as
much where it starts a run of flat steps, that being where the closure gains an exchange, so the counter of completions
it steers by counts each left half with the closures it will admit. The right half is then read back out of the left
one, and the coin of an exchange is flipped before either of the sites it moves is written, which is what lets both of
them be settled as they are reached rather than written and moved afterwards. Two coins are alive at a time, so three
working qubits carry the closure: the two coins, and one holding the conditions they are flipped and cleared against.

Writing it that way keeps the preparation a sequential generation, in that the qubits up to any site carry a
superposition of exactly the prefixes of that length, weighted by what each of them can still become, and nothing
written before is ever touched again. What it cannot buy is the memory. A sequential generation carries across any cut
at least the entanglement the state holds there, and here that grows with the length of the chain, so what the right
half is read from is the left half itself, no register of a few qubits standing in for it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy import ndarray
from qiskit import QuantumCircuit
from qiskit.circuit.library import XGate

from spin_chain_state_prep.common import apply_uniformly_controlled_ry_prefix, controlled_counter_step

__all__ = ["Hatem"]


def apply_controlled_ry(circuit: QuantumCircuit, angle: float, controls: list[int], target: int):
    """Applies an Ry rotation enabled by one or two controls, out of CX and single-qubit rotations alone.
    A control halves the angle and sandwiches its negative between two CX, which cancels the rotation where the control
    is clear and leaves it whole where it is set. A second control repeats that construction around the first.
    :param circuit: Circuit receiving the rotation.
    :param angle: Rotation angle applied where every control is set.
    :param controls: One or two control qubits, the second of which the two-control construction flips and restores.
    :param target: Qubit receiving the rotation."""
    if len(controls) == 1:
        circuit.ry(angle / 2, target)
        circuit.cx(controls[0], target)
        circuit.ry(-angle / 2, target)
        circuit.cx(controls[0], target)
        return
    apply_controlled_ry(circuit, angle / 2, controls[1:], target)
    circuit.cx(controls[0], controls[1])
    apply_controlled_ry(circuit, -angle / 2, controls[1:], target)
    circuit.cx(controls[0], controls[1])
    apply_controlled_ry(circuit, angle / 2, controls[:1], target)


def apply_signed_counter_step(circuit: QuantumCircuit, up_qubit: int, down_qubit: int, register_qubits: list[int], ancillas: list[int]):
    """Steps a little-endian binary counter up on an up step and down on a down step, a site taking at most one of them.
    One carry chain serves both directions: complementing the counter around an increment turns it into a decrement, so
    the bits are complemented on a down step, incremented if either step was taken, and complemented back.
    :param circuit: Circuit receiving the counter update.
    :param up_qubit: Qubit whose set state steps the counter up.
    :param down_qubit: Qubit whose set state steps the counter down.
    :param register_qubits: Counter qubits in little-endian order.
    :param ancillas: Clean temporary qubits available for carry computation."""
    for qubit in register_qubits:
        circuit.cx(down_qubit, qubit)
    circuit.cx(up_qubit, down_qubit)
    controlled_counter_step(circuit, down_qubit, register_qubits, ancillas)
    circuit.cx(up_qubit, down_qubit)
    for qubit in register_qubits:
        circuit.cx(down_qubit, qubit)


@dataclass
class HatemRegisters:
    """Places the registers a Hatem chain runs on, the sites first and the little the walk remembers behind them.
    Nothing is borrowed from the data qubits and no stack is kept: the closure carries no label of its own, so the walk
    remembers only how high the left half stands and whether the site before it stood still.
    :var num_sites: Number of sites in the chain, which is twice the length of its left half.
    :var num_qubits: Number of qubits the preparation occupies.
    :var height_qubits: Height-counter qubits in little-endian order.
    :var carry_qubits: Clean qubits the carry chain of the counter runs on.
    :var flag_qubits: Working qubits, the first of them holding whether the site before stood still while the left half
        is written, and the three of them carrying the coins of the closure's exchanges and their conditions afterwards."""
    num_sites: int
    num_qubits: int
    height_qubits: list[int]
    carry_qubits: list[int]
    flag_qubits: list[int]

    @classmethod
    def for_chain(cls, num_sites: int) -> HatemRegisters:
        """Hands the qubits of a chain out: two to each site, then the height counter, the qubits serving it and three flags.
        The counter holds the highest the left half can climb, which is one step per site of it. Two of the flags are
        the coins of the exchanges, of which two are alive at a time, and the third holds what they are decided against.
        :param num_sites: Number of sites in the chain.
        :return: Registers a chain of that length is prepared on."""
        height_size = (num_sites // 2).bit_length()
        flag_base = 2 * num_sites + height_size + max(height_size - 1, 0)
        return cls(num_sites, flag_base + 3, [2 * num_sites + bit for bit in range(height_size)],
                   [2 * num_sites + height_size + index for index in range(max(height_size - 1, 0))],
                   [flag_base + index for index in range(3)])


class Hatem:
    """Prepares the uniform superposition of the Hatem state's words, and counts and enumerates them.
    Only the left half is ever chosen, so everything here is counted on it: the walk it traces, and the number of
    closures that walk admits, which is what weights it against the others."""

    def prepare(self, num_sites: int) -> QuantumCircuit:
        """Builds the exact preparation circuit of the state.
        :param num_sites: Even number of sites in the chain, half of which the left block occupies.
        :return: Quantum circuit preparing the uniform superposition of every word of the state."""
        assert num_sites >= 2 and num_sites % 2 == 0, "the chain splits into two halves, so num_sites has to be even"
        registers = HatemRegisters.for_chain(num_sites)
        circuit = QuantumCircuit(registers.num_qubits)
        counts = self.build_completion_counts(num_sites)
        # Nothing stands before the first site, which is the case a flat step leaves behind: a leading run of flat steps
        # is the one the closure cannot exchange, having no step of its own to reach back to.
        circuit.x(registers.flag_qubits[0])
        for prepared_sites in range(num_sites // 2):
            self.apply_left_step(circuit, counts, registers, prepared_sites)
        self.apply_closure(circuit, registers)
        return circuit

    @staticmethod
    def build_completion_counts(num_sites: int) -> list[list[list[int]]]:
        """Builds counts[sites_left][height][follows_flat] for the left halves of the state, closures included.
        A left half is counted once per closure it admits, which is what makes these the counts the whole chain is
        weighted by rather than the counts of the left half alone. That weight enters one site at a time: a flat step
        gives the closure an exchange, and so counts twice, unless the step before it stood still as well.
        :param num_sites: Even number of sites in the chain.
        :return: Weighted completion counts indexed by the sites the left half has left, by the height it stands at,
            and by whether the site before it stood still."""
        half = num_sites // 2
        counts = [[[0, 0] for _ in range(half + 2)] for _ in range(half + 1)]
        # A left half that is written out is completed by the empty word alone, from whatever height it reached.
        counts[0] = [[1, 1] for _ in range(half + 2)]
        for sites_left in range(1, half + 1):
            for height in range(half + 1):
                for follows_flat in (0, 1):
                    counts[sites_left][height][follows_flat] = counts[sites_left - 1][height + 1][0] \
                        + (counts[sites_left - 1][height - 1][0] if height else 0) \
                        + (2 - follows_flat) * counts[sites_left - 1][height][1]
        return counts

    def apply_left_step(self, circuit: QuantumCircuit, counts: list[list[list[int]]], registers: HatemRegisters, prepared_sites: int):
        """Writes one site of the left half and folds it into the height counter and the flat-step flag.
        :param circuit: Circuit receiving the site preparation.
        :param counts: Weighted completion counts as build_completion_counts indexes them.
        :param registers: Registers of the chain.
        :param prepared_sites: Number of sites of the left half already written, which is the site being written now."""
        up_qubit, down_qubit = 2 * prepared_sites, 2 * prepared_sites + 1
        up_angles, down_angles = self.build_step_angles(counts, registers, prepared_sites)
        controls = [registers.flag_qubits[0], *registers.height_qubits]
        apply_uniformly_controlled_ry_prefix(circuit, up_angles, controls, up_qubit)
        # A down step is only taken where no up step was, which the half-angle sandwich conditions it on: the two halves
        # add up to the whole angle where the up qubit is clear and cancel each other where it is set.
        half_down_angles = down_angles / 2
        apply_uniformly_controlled_ry_prefix(circuit, half_down_angles, controls, down_qubit)
        circuit.cx(up_qubit, down_qubit)
        apply_uniformly_controlled_ry_prefix(circuit, half_down_angles, controls, down_qubit)
        circuit.cx(up_qubit, down_qubit)
        apply_signed_counter_step(circuit, up_qubit, down_qubit, registers.height_qubits, registers.carry_qubits)
        # The flag is the negation of the step just written, a site standing still being the one setting neither qubit,
        # so the site before it is XORed back out and this one XORed in.
        if prepared_sites:
            circuit.cx(up_qubit - 2, registers.flag_qubits[0])
            circuit.cx(down_qubit - 2, registers.flag_qubits[0])
        circuit.cx(up_qubit, registers.flag_qubits[0])
        circuit.cx(down_qubit, registers.flag_qubits[0])

    @staticmethod
    def build_step_angles(counts: list[list[list[int]]], registers: HatemRegisters, prepared_sites: int) -> tuple[ndarray[float], ndarray[float]]:
        """Builds the angle tables of one site of the left half, indexed the way its multiplexors read their controls.
        The index runs the flat-step flag fastest and the height above it, which leaves the heights the left half
        cannot have climbed to yet at the end of the table, where the prefix synthesis is free to do as it likes.
        :param counts: Weighted completion counts as build_completion_counts indexes them.
        :param registers: Registers of the chain.
        :param prepared_sites: Number of sites of the left half already written, which is the site being written now.
        :return: Up-step angles, and down-step angles conditioned on no up step having been taken."""
        sites_left = registers.num_sites // 2 - prepared_sites
        up_angles = np.zeros(2 * (prepared_sites + 1))
        down_angles = np.zeros_like(up_angles)
        # A site can only stand as high as the sites written before it climbed.
        for height in range(prepared_sites + 1):
            for follows_flat in (0, 1):
                index = 2 * height + follows_flat
                climbed = counts[sites_left - 1][height + 1][0]
                fell = counts[sites_left - 1][height - 1][0] if height else 0
                stood = (2 - follows_flat) * counts[sites_left - 1][height][1]
                if climbed + fell + stood:
                    up_angles[index] = 2 * np.arcsin(np.sqrt(climbed / (climbed + fell + stood)))
                if fell + stood:
                    down_angles[index] = 2 * np.arcsin(np.sqrt(fell / (fell + stood)))
        return up_angles, down_angles

    @staticmethod
    def apply_closure(circuit: QuantumCircuit, registers: HatemRegisters):
        """Writes the right half site by site, each site final as it is written.
        :param circuit: Circuit receiving the closure.
        :param registers: Registers of the chain."""
        half = registers.num_sites // 2
        scratch = registers.flag_qubits[2]
        # The first flag is done carrying the left half's last step and is needed clear to serve as the first coin.
        circuit.cx(2 * (half - 1), registers.flag_qubits[0])
        circuit.cx(2 * (half - 1) + 1, registers.flag_qubits[0])
        circuit.x(registers.flag_qubits[0])
        for position in range(half):
            coin, previous_coin = registers.flag_qubits[position % 2], registers.flag_qubits[(position + 1) % 2]
            closure, target = 2 * (half - 1 - position), 2 * (half + position)
            # An exchange opens where a flat closure step is followed by a moving one, and its coin is flipped here,
            # one site before the exchange would move anything, so that both sites can be written already settled.
            if position < half - 1:
                circuit.append(XGate().control(2, ctrl_state=0), [closure, closure + 1, scratch])
                for direction in (0, 1):
                    # The site goes first and the scratch second: the construction flips its second control
                    # and puts it back, and a site already written is not one to touch again.
                    apply_controlled_ry(circuit, np.pi / 2, [closure - 2 + direction, scratch], coin)
                circuit.append(XGate().control(2, ctrl_state=0), [closure, closure + 1, scratch])
            # The site takes the closure step of its own position, turned around as the closure turns every step, unless
            # the exchange before it moved that step one site back and left this one standing still.
            circuit.append(XGate().control(2, ctrl_state=0b10), [previous_coin, closure + 1, target])
            circuit.append(XGate().control(2, ctrl_state=0b10), [previous_coin, closure, target + 1])
            # Where its own exchange fired it takes the step standing after it instead, which its own position held flat.
            if position < half - 1:
                circuit.ccx(coin, closure - 1, target)
                circuit.ccx(coin, closure - 2, target + 1)
            apply_signed_counter_step(circuit, target, target + 1, registers.height_qubits, registers.carry_qubits)
            # The coin before this site is spent. Where it fell, the site it moved a step onto stands where the closure
            # left a flat step, and that is what clears it.
            if position:
                circuit.append(XGate().control(2, ctrl_state=0), [closure + 2, closure + 3, scratch])
                for direction in (0, 1):
                    circuit.ccx(scratch, target - 2 + direction, previous_coin)
                circuit.append(XGate().control(2, ctrl_state=0), [closure + 2, closure + 3, scratch])

    @staticmethod
    def target_indices(num_sites: int) -> list[int]:
        """Returns little-endian basis indices of every word, a site spending one qubit on each direction.
        :param num_sites: Even number of sites in the chain.
        :return: Basis indices of every left half paired with every closure it admits."""
        def record(steps: list[int], height: int):
            """Extends a left half step by step and writes out its closures once it is whole.
            :param steps: Steps of the left half chosen so far.
            :param height: Height those steps have climbed to."""
            if len(steps) == num_sites // 2:
                write_closures(steps)
                return
            for step in (1, 0, -1):
                if height + step < 0:
                    continue
                steps.append(step)
                record(steps, height + step)
                steps.pop()

        def write_closures(steps: list[int]):
            """Writes the index of every word closing a left half, one per subset of the exchanges its closure admits.
            :param steps: Steps of the whole left half."""
            closure = [-step for step in reversed(steps)]
            exchangeable = [index for index in range(len(closure) - 1) if not closure[index] and closure[index + 1]]
            for subset in range(1 << len(exchangeable)):
                right = list(closure)
                for bit, index in enumerate(exchangeable):
                    if subset >> bit & 1:
                        right[index], right[index + 1] = right[index + 1], right[index]
                indices.append(sum(1 << (2 * site + (step < 0)) for site, step in enumerate(steps + right) if step))

        indices = []
        record([], 0)
        return indices

