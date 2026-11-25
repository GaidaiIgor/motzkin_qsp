"""Prepares mirror chains whose right half reverses and negates a nonnegative, freely ending left-half walk.

The default preparations sample the midpoint height, consume it while generating the left half backward, then
copy the reflection. They improve both measured resources at N=40 and borrow all workspace from the right half.
The amplified preparations remain available explicitly, with O(N log N) CX count and depth.
Independent mirrored pairs cannot enforce nonnegativity: the allowed left halves have correlated steps.

The SG preparations retain the original site-by-site construction. Its completion counts stop at the midpoint,
where any height is allowed; the right-half sites copy their partners and unwind the counter. Every completed
iteration has the final state's computational-basis probabilities on the prepared prefix. These preparations
use O(N ** 2) gates in the unpruned angle-table model and remain available through sequential=True.

Both constructions share the target enumeration and the family-specific reflection: Motzkin crosses the up/down
qubits, whereas Fredkin copies and negates its single direction qubit. A middle cut has one equal Schmidt value
per left half, giving entropy linear in the chain length."""
from abc import ABC, abstractmethod
from math import asin, comb, pi, sqrt
from typing import ClassVar

import numpy as np
from numpy import ndarray
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.synthesis import synth_mcx_2_clean_kg24

from spin_chain_state_prep.common import apply_uniformly_controlled_ry_prefix, controlled_counter_step
from spin_chain_state_prep.limbo.alt_prep import OneColorFredkinDepthPrep, OneColorMotzkinDepthPrep, WalkVariantPrep
from spin_chain_state_prep.preparation import Layout, WalkStatePrep

__all__ = ["get_mirror_prep", "OneColorMotzkinMirrorPrep", "OneColorFredkinMirrorPrep",
           "OneColorMotzkinMirrorSGPrep", "OneColorFredkinMirrorSGPrep", "OneColorMotzkinMirrorReversePrep",
           "OneColorMotzkinMirrorReverseDepthPrep", "OneColorFredkinMirrorReversePrep"]


def get_mirror_prep(family: str, sequential: bool = False, optimization_target: str = "cx") -> WalkStatePrep:
    """Resolves a walk family to the preparation of its colorless mirror state.
    :param family: Walk family the chain is built on, either motzkin or fredkin.
    :param sequential: Whether to use the original site-by-site preparation instead of generating backward from the midpoint.
    :param optimization_target: CX count or depth target for the unrestricted construction, selected at N=40.
    :return: Preparation building that family's exact mirror state."""
    if sequential:
        return {"motzkin": OneColorMotzkinMirrorSGPrep, "fredkin": OneColorFredkinMirrorSGPrep}[family]()
    return {"motzkin": {"cx": OneColorMotzkinMirrorReversePrep, "depth": OneColorMotzkinMirrorReverseDepthPrep},
            "fredkin": {"cx": OneColorFredkinMirrorReversePrep, "depth": OneColorFredkinMirrorReversePrep}}[family][optimization_target]()


class MirrorSGPrep(WalkVariantPrep, ABC):
    """Closes a chain with its own left half reflected through the middle, on the registers its family already keeps.
    A site of a mirror chain is a site of the family's own chain and works on the same height counter and the same
    branch rotations, so what is written here is the three places the reflection enters: the counts a left-half site
    steers by, the copy standing in for a right-half site's rotation, and the even length the two halves need to be
    the same size. Each family supplies the copy itself, a step being turned around differently where it is held
    differently, and closes its last site as it always has."""
    def prepare(self, num_sites: int) -> QuantumCircuit:
        """Builds the exact preparation circuit of a mirror chain, whose length has to be even.
        The reflection maps the sites of one half onto the sites of the other, so the two halves are the same length.
        :param num_sites: Even number of sites in the chain, half of them free and half of them mirrored.
        :return: Quantum circuit preparing the uniform superposition of every mirror word."""
        assert num_sites >= 2 and num_sites % 2 == 0, "the chain splits into two halves, so num_sites has to be even"
        return super().prepare(num_sites)

    @classmethod
    def build_completion_counts(cls, num_sites: int) -> list[list[int]]:
        """Builds counts[sites_left][height] for the words completing a mirror chain from a height.
        A right-half site has its step read off the left half rather than chosen, so from anywhere in that half exactly
        one word completes the chain, which is the row of ones the table starts out as and the middle row it counts
        back from. The left half is counted as the free walk it is, one that never goes below zero and may stop at
        whatever height it has reached, the row at the middle being what says it may stop there at all. Only the
        heights a row can actually stand at are counted, the rest being read by no reachable height.
        :param num_sites: Even number of sites in the chain.
        :return: Completion counts indexed by the sites the chain has left and the height it stands at."""
        half = num_sites // 2
        counts = [[1] * (half + 2) for _ in range(num_sites + 1)]
        for sites_left in range(half + 1, num_sites + 1):
            for height in range(half + 1):
                counts[sites_left][height] = counts[sites_left - 1][height + 1] \
                    + (counts[sites_left - 1][height] if cls.has_flat_step else 0) + (counts[sites_left - 1][height - 1] if height else 0)
        return counts

    def prepare_directions(self, circuit: QuantumCircuit, counts: list[list[int]], layout: Layout):
        """Rotates a left-half site's step into being, and reads a right-half site's step off the site it mirrors.
        Copying is all a right-half site does of its own, the counter update that follows being the one the template
        gives every site.
        :param circuit: Circuit receiving the direction preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param layout: Layout of the site being prepared."""
        if layout.prepared_sites < layout.num_sites // 2:
            super().prepare_directions(circuit, counts, layout)
            return
        mirrored_layout = self.layout_class.at(layout.num_sites, layout.num_sites - 1 - layout.prepared_sites)
        self.copy_mirrored_step(circuit, layout.site_qubits, mirrored_layout.site_qubits)

    @abstractmethod
    def copy_mirrored_step(self, circuit: QuantumCircuit, site_qubits: list[int], mirrored_qubits: list[int]):
        """Writes a site's step as the step of the site it mirrors, turned around as the reflection turns every step.
        :param circuit: Circuit receiving the copy.
        :param site_qubits: Qubits of the site being written.
        :param mirrored_qubits: Qubits of the site it mirrors."""

    @classmethod
    def target_indices(cls, num_sites: int) -> list[int]:
        """Returns little-endian basis indices of every word, in the site encoding of this family's layout.
        :param num_sites: Even number of sites in the chain.
        :return: Basis indices of every left half followed by the reflection closing it."""
        def record(steps: list[int], height: int):
            """Extends a left half step by step and writes out the word it closes into once it is whole.
            :param steps: Steps of the left half chosen so far.
            :param height: Height those steps have climbed to."""
            if len(steps) == num_sites // 2:
                word = steps + [-step for step in reversed(steps)]
                # A site writes its up step to its first qubit and its down step to the one after it, except where the
                # family always steps: one qubit tells the direction outright there, so a down step writes nothing.
                indices.append(sum(1 << (qubits_per_site * site + 1) if step < 0 else 1 << (qubits_per_site * site)
                                   for site, step in enumerate(word) if step > 0 or (step < 0 and cls.has_flat_step)))
                return
            for step in (1, 0, -1) if cls.has_flat_step else (1, -1):
                if height + step < 0:
                    continue
                steps.append(step)
                record(steps, height + step)
                steps.pop()

        qubits_per_site = cls.layout_class.qubits_per_site
        indices = []
        record([], 0)
        return indices


class OneColorMotzkinMirrorSGPrep(MirrorSGPrep, OneColorMotzkinDepthPrep):
    """Prepares the exact colorless mirror Motzkin state, one site at a time and each site final where it stands."""
    def copy_mirrored_step(self, circuit: QuantumCircuit, site_qubits: list[int], mirrored_qubits: list[int]):
        """Crosses the two step qubits over, an up step mirroring into a down one and a down step into an up one.
        A flat step mirrors into itself, which the crossover gives for free: neither qubit is set to copy across.
        :param circuit: Circuit receiving the copy.
        :param site_qubits: Qubits of the site being written.
        :param mirrored_qubits: Qubits of the site it mirrors."""
        circuit.cx(mirrored_qubits[1], site_qubits[0])
        circuit.cx(mirrored_qubits[0], site_qubits[1])


class OneColorFredkinMirrorSGPrep(MirrorSGPrep, OneColorFredkinDepthPrep):
    """Prepares the exact colorless mirror Fredkin state, one site at a time and each site final where it stands."""
    def copy_mirrored_step(self, circuit: QuantumCircuit, site_qubits: list[int], mirrored_qubits: list[int]):
        """Copies the lone step qubit and flips it, a site that always steps mirroring into the other direction.
        :param circuit: Circuit receiving the copy.
        :param site_qubits: Qubits of the site being written.
        :param mirrored_qubits: Qubits of the site it mirrors."""
        circuit.cx(mirrored_qubits[0], site_qubits[0])
        circuit.x(site_qubits[0])


class MirrorPrep(MirrorSGPrep, ABC):
    """Prepares uniform nonnegative left halves by recursive exact amplification, then reflects them.
    A quarter-length valid prefix followed by independent steps succeeds with probability at least 1/4. Diluting
    that probability to exactly 1/4 makes one Grover iteration exact. Repeating the construction recursively costs
    O(N log N) CX gates and depth. The right half temporarily holds the flags, counter, scratch and dilution qubits;
    only short chains need additional workspace."""
    def prepare(self, num_sites: int) -> QuantumCircuit:
        """Builds an exact mirror state without requiring intermediate states to have the target prefix statistics.
        :param num_sites: Even number of sites, at least two.
        :return: Mirror preparation with all ancillary qubits returned to zero."""
        assert num_sites >= 2 and num_sites % 2 == 0, "the chain splits into two halves, so num_sites has to be even"
        half = num_sites // 2
        num_qubits = self.layout_class.qubits_per_site * num_sites + self.get_num_ancillas(num_sites)
        coin_count = (half.bit_length() + 1) // 2 if half > 1 else 0
        coins = list(range(num_qubits - coin_count, num_qubits))
        workspace = list(range(self.layout_class.qubits_per_site * half, num_qubits - coin_count))
        circuit = self.prepare_prefix(half, num_qubits, workspace, coins)
        for site in range(half):
            self.copy_mirrored_step(circuit, self.layout_class.at(num_sites, num_sites - 1 - site).site_qubits,
                                    self.layout_class.at(num_sites, site).site_qubits)
        return circuit

    def get_num_ancillas(self, num_sites: int) -> int:
        """Sizes the signed counter, shared carry scratch and one dilution qubit per recursive level.
        :param num_sites: Even number of sites in the mirror chain.
        :return: Extra workspace beyond the borrowed right half, zero for sufficiently large chains."""
        half = num_sites // 2
        if half == 1:
            return 0
        width = half.bit_length() + self.has_flat_step
        flags = half if self.has_flat_step else (half + 1) // 2
        return max(0, flags + width + max(2, width - 1) + (half.bit_length() + 1) // 2 - self.layout_class.qubits_per_site * half)

    def prepare_prefix(self, num_sites: int, num_qubits: int, workspace: list[int], coins: list[int]) -> QuantumCircuit:
        """Amplifies a uniform extension of a shorter meander into the uniform meander of the requested length.
        :param num_sites: Number of left-half sites to prepare, starting at site zero.
        :param num_qubits: Total circuit width, including clean workspace.
        :param workspace: Clean qubits disjoint from the left half and all dilution qubits.
        :param coins: Clean dilution qubits, one available per remaining recursive level.
        :return: Prefix preparation leaving workspace and dilution qubits clean."""
        if num_sites <= 1:
            circuit = QuantumCircuit(num_qubits)
            if num_sites:
                if self.has_flat_step:
                    circuit.ry(pi / 2, 0)
                else:
                    circuit.x(0)
            return circuit
        shorter = num_sites // 4
        initial = self.prepare_prefix(shorter, num_qubits, workspace, coins[1:])
        for site in range(shorter, num_sites):
            if self.has_flat_step:
                initial.ry(2 * asin(1 / sqrt(3)), 2 * site)
                initial.cry(pi / 2, 2 * site, 2 * site + 1, ctrl_state=0)
            else:
                initial.h(site)
        probability = self.count_prefixes(num_sites) / \
            ((3 if self.has_flat_step else 2) ** (num_sites - shorter) * self.count_prefixes(shorter))
        initial.ry(2 * asin(1 / sqrt(4 * probability)), coins[0])
        circuit = initial.copy()
        self.mark_prefixes(circuit, num_sites, workspace, coins[0])
        circuit.compose(initial.inverse(), inplace=True)
        # Inverting the shorter preparation can populate its coins, so the reflection must include them too.
        inputs = [*range(self.layout_class.qubits_per_site * num_sites), *coins]
        circuit.x(inputs)
        self.phase_flip(circuit, inputs, workspace[:2])
        circuit.x(inputs)
        circuit.compose(initial, inplace=True)
        # The two negative reflections implement the Grover rotation with an overall minus sign.
        circuit.global_phase += pi
        circuit.x(coins[0])
        return circuit

    @classmethod
    def count_prefixes(cls: type["MirrorPrep"], num_sites: int) -> int:
        """Counts nonnegative walks using the Motzkin meander recurrence or the binary ballot count.
        :param num_sites: Length of the free-ending walk, including zero for the empty walk.
        :return: Exact number of valid left halves."""
        if cls.has_flat_step:
            previous, count = 1, 1
            for length in range(1, num_sites + 1):
                previous, count = count, 2 * count + 3 * (length - 1) * previous // (length + 1)
            return count
        return comb(num_sites, num_sites // 2)

    def mark_prefixes(self, circuit: QuantumCircuit, num_sites: int, workspace: list[int], coin: int):
        """Negates precisely the nonnegative paths whose dilution qubit is one, then clears the signed-height scan.
        Fredkin tracks floor(height / 2); its sign is negative exactly when the full height is negative.
        :param circuit: Circuit receiving the phase oracle.
        :param num_sites: Number of left-half sites to inspect.
        :param workspace: Clean flags, signed counter and carry scratch, in that order.
        :param coin: Dilution qubit included in the success predicate."""
        flags = workspace[:num_sites if self.has_flat_step else (num_sites + 1) // 2]
        width = num_sites.bit_length() + self.has_flat_step
        counter = workspace[len(flags):len(flags) + width]
        carries = workspace[len(flags) + width:len(flags) + width + max(2, width - 1)]
        scan = QuantumCircuit(circuit.num_qubits)
        for site in range(num_sites):
            if self.has_flat_step:
                layout = self.layout_class(2 * num_sites, site, [2 * site, 2 * site + 1, 2 * site + 1], [], counter, carries)
                self.update_height(scan, layout)
            elif site % 2:
                controlled_counter_step(scan, site, counter, carries)
            else:
                scan.x(site)
                controlled_counter_step(scan, site, counter, carries, -1)
                scan.x(site)
            # A Fredkin walk first crosses below zero at an odd prefix, so only those prefixes need flags.
            if self.has_flat_step or site % 2 == 0:
                scan.cx(counter[-1], flags[site if self.has_flat_step else site // 2])
        circuit.compose(scan, inplace=True)
        circuit.x(flags)
        self.phase_flip(circuit, [*flags, coin], carries)
        circuit.x(flags)
        circuit.compose(scan.inverse(), inplace=True)

    @staticmethod
    def phase_flip(circuit: QuantumCircuit, qubits: list[int], scratch: list[int]):
        """Negates the all-one basis state using a linear-CX library decomposition with two clean scratch qubits.
        :param circuit: Circuit receiving the reflection.
        :param qubits: Qubits that must all equal one for the phase flip.
        :param scratch: At least two clean qubits disjoint from the reflected register."""
        reflection = synth_mcx_2_clean_kg24(len(qubits) - 1)
        circuit.h(qubits[-1])
        circuit.compose(reflection, [*qubits, *scratch[:reflection.num_qubits - len(qubits)]], inplace=True)
        circuit.h(qubits[-1])


class OneColorMotzkinMirrorPrep(MirrorPrep, OneColorMotzkinMirrorSGPrep):
    """Prepares the exact colorless Motzkin mirror with O(N log N) CX gates and asymptotically no extra qubits."""


class OneColorFredkinMirrorPrep(MirrorPrep, OneColorFredkinMirrorSGPrep):
    """Prepares the exact colorless Fredkin mirror with O(N log N) CX gates and asymptotically no extra qubits."""


class ReverseMirrorPrep(MirrorSGPrep, ABC):
    """Consumes a sampled midpoint height while generating the left half backward, then reflects the completed half.
    The counter and its carries borrow clean right-half qubits and return them before the reflected copy.
    :var activity_encoding: Whether Motzkin temporarily stores activity and direction separately to reduce CX count."""
    activity_encoding: ClassVar[bool] = False
    get_num_ancillas = WalkStatePrep.get_num_ancillas

    def prepare(self, num_sites: int) -> QuantumCircuit:
        """Builds the exact mirror state by consuming the height register during backward generation.
        :param num_sites: Even number of sites, at least two.
        :return: Mirror circuit using only the physical data qubits."""
        assert num_sites >= 2 and num_sites % 2 == 0, "the chain splits into two halves, so num_sites has to be even"
        half = num_sites // 2
        walk = OneColorMotzkinDepthPrep() if self.has_flat_step else OneColorFredkinDepthPrep()
        counts = walk.build_completion_counts(num_sites)
        circuit = QuantumCircuit(self.layout_class.qubits_per_site * num_sites)
        width = self.layout_class.get_counter_size(half)
        counter = list(range(self.layout_class.qubits_per_site * half, self.layout_class.qubits_per_site * half + width))
        carries = list(range(counter[-1] + 1, counter[-1] + width)) if width >= 3 else []
        heights = range(half + 1) if self.has_flat_step else range(half % 2, half + 1, 2)
        normalization = sum(counts[half][height] for height in heights)
        amplitudes = np.zeros(2 ** width)
        amplitudes[:len(heights)] = np.sqrt([counts[half][height] / normalization for height in heights])
        if width:
            circuit.append(StatePreparation(amplitudes), counter)
        for remaining in range(half, 0, -1):
            active_counter = counter[:self.layout_class.get_counter_size(remaining)]
            site = self.layout_class.qubits_per_site * (remaining - 1)
            if not self.has_flat_step:
                # A fictitious chain cut at its midpoint has precisely the shrinking height bounds needed here.
                layout = self.layout_class(2 * remaining, remaining, [site, site], [], active_counter, carries)
                walk.prepare_directions(circuit, counts, layout)
                walk.update_height(circuit, layout)
                circuit.x(site)
                continue
            first, second = (site + 1, site) if self.activity_encoding else (site, site + 1)
            first_angles, second_angles = self.get_reverse_angles(counts, remaining)
            apply_uniformly_controlled_ry_prefix(circuit, first_angles, active_counter, first)
            apply_uniformly_controlled_ry_prefix(circuit, second_angles, active_counter, second)
            circuit.cx(first, second)
            apply_uniformly_controlled_ry_prefix(circuit, -second_angles if self.activity_encoding else second_angles, active_counter, second)
            circuit.cx(first, second)
            if self.activity_encoding:
                for qubit in active_counter:
                    circuit.cx(site, qubit)
                controlled_counter_step(circuit, site + 1, active_counter, carries)
                for qubit in active_counter:
                    circuit.cx(site, qubit)
                circuit.cx(site, site + 1)
            else:
                layout = self.layout_class(num_sites, remaining - 1, [site, site + 1, site + 1], [], active_counter, carries)
                update = QuantumCircuit(circuit.num_qubits)
                walk.update_height(update, layout)
                circuit.compose(update.inverse(), inplace=True)
        for site in range(half):
            self.copy_mirrored_step(circuit, self.layout_class.at(num_sites, num_sites - 1 - site).site_qubits,
                                    self.layout_class.at(num_sites, site).site_qubits)
        return circuit

    def get_reverse_angles(self, counts: list[list[int]], remaining: int) -> tuple[ndarray, ndarray]:
        """Computes Motzkin branch angles for the sampled height, including either activity or up/down encoding.
        :param counts: Counts of nonnegative prefixes by length and final height.
        :param remaining: Number of left-half sites still to generate.
        :return: First rotation angles and half of the conditional second rotation angles."""
        up = [counts[remaining - 1][height - 1] if height else 0 for height in range(remaining + 1)]
        down = counts[remaining - 1][1:remaining + 2]
        first = [upward + downward for upward, downward in zip(up, down)] if self.activity_encoding else up
        first_angles = 2 * np.arcsin(np.sqrt([weight / counts[remaining][height] for height, weight in enumerate(first)]))
        second = up if self.activity_encoding else down
        totals = first if self.activity_encoding else [counts[remaining - 1][height] + down[height] for height in range(remaining + 1)]
        # A zero conditional denominator belongs to a branch that the first rotation never enters.
        second_angles = np.arcsin(np.sqrt([weight / total if total else 0 for weight, total in zip(second, totals)]))
        return first_angles, second_angles


class OneColorMotzkinMirrorReversePrep(ReverseMirrorPrep, OneColorMotzkinMirrorSGPrep):
    """Prepares the Motzkin mirror backward using the lower-CX activity encoding selected at N=40.
    :var activity_encoding: Whether to hold the nonflat flag explicitly during height updates."""
    activity_encoding: ClassVar[bool] = True


class OneColorMotzkinMirrorReverseDepthPrep(ReverseMirrorPrep, OneColorMotzkinMirrorSGPrep):
    """Prepares the Motzkin mirror backward using the lower-depth up/down encoding selected at N=40."""


class OneColorFredkinMirrorReversePrep(ReverseMirrorPrep, OneColorFredkinMirrorSGPrep):
    """Prepares the Fredkin mirror backward with the same circuit for the CX and depth targets."""
