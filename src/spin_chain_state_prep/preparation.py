"""Defines the colored-walk state-preparation class hierarchy and its circuit primitives.

The get_motzkin_circuit and get_fredkin_circuit factories dispatch on the optimization target to a
concrete leaf below; every class shares the WalkStatePrep template and the TwoColorPrep color stack:

    WalkStatePrep  (abstract)
    +-- TwoColorPrep  (abstract)
        +-- ColoredMotzkinPrep  (abstract; 3 qubits/site)
        |   +-- MotzkinAncillaPrep  (abstract; binary height counter)
        |   |   +-- MotzkinCXPrep  (target "cx")
        |   |   +-- MotzkinDepthPrep  (target "depth")
        |   +-- MotzkinQubitPrep  (target "qubits"; ancilla-free)
        +-- ColoredFredkinPrep  (abstract; 2 qubits/site)
            +-- FredkinAncillaPrep  (targets "cx" and "depth", which coincide)
            +-- FredkinQubitPrep  (target "qubits"; ancilla-free)

Each concrete preparation hands its qubits out through the matching layout below, which owns both the placement and
every query about it:

    Layout  (abstract)
    +-- MotzkinLayout  (3 qubits/site: up, down, color)
    |   +-- MotzkinQubitLayout  (sentinel stack, borrowed counter)
    +-- FredkinLayout  (2 qubits/site: step, color)
        +-- FredkinQubitLayout  (sentinel stack, no counter)"""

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
    controlled_counter_step, rp_ccx, rp_cswap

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


class WalkStatePrep(ABC):
    """Prepares colored walk states through a family- and target-specific template."""

    def prepare_template(self, circuit: QuantumCircuit, counts: list[list[int]], layout: dict[int, dict[str, list[int]]]) -> QuantumCircuit:
        """Builds a circuit through the common colored-walk preparation flow.
        :param circuit: Target-sized circuit receiving the preparation.
        :param counts: Completion-count table defining the site count and maximum height.
        :param layout: Qubit lists of every register, keyed by the sites prepared and then by the register name.
        :return: Quantum circuit preparing the requested colored walk state."""
        num_sites = len(counts) - 1
        self.initialize_registers(circuit, layout)
        for prepared_sites in range(num_sites - 1):
            self.prepare_site(circuit, counts, prepared_sites, layout)
        self.finalize_registers(circuit, num_sites, layout)
        return circuit

    def initialize_registers(self, circuit: QuantumCircuit, layout: dict[int, dict[str, list[int]]]):
        """Leaves work registers in their zero-initialized state.
        :param circuit: Circuit whose work registers remain zero initialized.
        :param layout: Qubit lists of every register, keyed by the sites prepared and then by the register name."""

    def prepare_site(self, circuit: QuantumCircuit, counts: list[list[int]], prepared_sites: int, layout: dict[int, dict[str, list[int]]]):
        """Prepares one site and updates the walk registers.
        :param circuit: Circuit receiving the site preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param prepared_sites: Number of sites already prepared, which is zero before the walk has taken any step.
        :param layout: Qubit lists of every register, keyed by the sites prepared and then by the register name."""
        self.prepare_directions(circuit, counts, prepared_sites, layout)
        self.prepare_color(circuit, prepared_sites)
        self.update_registers(circuit, counts, prepared_sites, layout)

    @abstractmethod
    def prepare_directions(self, circuit: QuantumCircuit, counts: list[list[int]], prepared_sites: int):
        """Prepares family-specific direction degrees of freedom for one site.
        :param circuit: Circuit receiving the direction preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param prepared_sites: Number of sites already prepared, which is zero before the walk has taken any step."""

    @abstractmethod
    def prepare_color(self, circuit: QuantumCircuit, prepared_sites: int):
        """Prepares family-specific color degrees of freedom for one site.
        :param circuit: Circuit receiving the color preparation.
        :param prepared_sites: Number of sites already prepared, which is zero before the walk has taken any step."""

    @abstractmethod
    def update_registers(self, circuit: QuantumCircuit, counts: list[list[int]], prepared_sites: int):
        """Updates family-specific height and color-stack registers.
        :param circuit: Circuit receiving the register update.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param prepared_sites: Number of sites already prepared, which is zero before the walk has taken any step."""

    @abstractmethod
    def finalize_registers(self, circuit: QuantumCircuit, num_sites: int):
        """Finalizes the last site and cleans family-specific work registers.
        :param circuit: Circuit receiving the final operations.
        :param num_sites: Number of sites in the walk."""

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
    """Provides the two-color primitives shared by both walk families: the color-stack qubit layout and the up-step angle."""

    def get_stack_qubits(self, qubits_per_site: int, num_sites: int, prepared_sites: int) -> list[int]:
        """Returns the color-stack qubits that hold something once the given number of sites has been prepared.
        Index 0 is the stack top, held in the last data qubit; deeper slots run downward in qubit index. At height h the
        colors fill stack indices 0 to h - 1, so the window spans every index the height reachable by then can fill.
        :param qubits_per_site: Number of qubits encoding one site.
        :param num_sites: Number of sites in the walk.
        :param prepared_sites: Number of sites already prepared, which is zero before the walk has taken any step.
        :return: Stack qubits from the top down, one for every index the stack can fill by then."""
        return [qubits_per_site * num_sites - 1 - stack_index for stack_index in range(self.get_max_height(num_sites, prepared_sites))]

    def get_height_qubits(self, qubits_per_site: int, num_sites: int, prepared_sites: int) -> list[int]:
        """Returns the binary height-counter qubits holding the height once the given number of sites has been prepared.
        The counter lives in a register of its own past the data qubits, so only its width depends on the count, through
        the largest height reachable by then.
        :param qubits_per_site: Number of qubits encoding one site.
        :param num_sites: Number of sites in the walk.
        :param prepared_sites: Number of sites already prepared, which is zero before the walk has taken any step.
        :return: Counter qubits in little-endian order, empty while only height zero is reachable."""
        register_base = qubits_per_site * num_sites
        return list(range(register_base, register_base + self.get_max_height(num_sites, prepared_sites).bit_length()))

    def get_borrowable_qubits(self, qubits_per_site: int, num_sites: int, prepared_sites: int) -> list[int]:
        """Returns the data qubits that stay zero once the given number of sites has been prepared, and so are free for
        the next site to borrow. The band starts above every site prepared by then and above the next one too, since that
        one is about to be written, and stops below the deeper of the stack standing there and the one it leaves behind.
        :param qubits_per_site: Number of qubits encoding one site.
        :param num_sites: Number of sites in the walk.
        :param prepared_sites: Number of sites already prepared, which is zero before the walk has taken any step.
        :return: Borrowable qubits in ascending order, from just above the prepared sites to just below the stack."""
        deepest_stack_qubit = max(self.get_stack_qubits(qubits_per_site, num_sites, prepared_sites),
                                  self.get_stack_qubits(qubits_per_site, num_sites, prepared_sites + 1), key=len)[-1]
        return list(range(qubits_per_site * (prepared_sites + 1), deepest_stack_qubit))

    def get_max_height(self, num_sites: int, prepared_sites: int) -> int:
        """Returns the highest height the walk can have reached once the given number of sites has been prepared.
        The walk climbs at most one step per site, so the height cannot exceed the sites prepared so far, and it has to
        fall back to zero within the sites that remain, so it cannot exceed those either.
        :param num_sites: Number of sites in the walk.
        :param prepared_sites: Number of sites already prepared, which is zero before the walk has taken any step.
        :return: Highest height reachable once that many sites have been prepared."""
        return min(prepared_sites, num_sites - prepared_sites)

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


class ColoredMotzkinPrep(TwoColorPrep, ABC):
    """Prepares 2-colored Motzkin states through a target-specific template."""

    def prepare_color(self, circuit: QuantumCircuit, prepared_sites: int):
        """Prepares the binary color qubit for a Motzkin up step.
        :param circuit: Circuit receiving the color preparation.
        :param prepared_sites: Number of sites already prepared, which is zero before the walk has taken any step."""
        circuit.ch(self.get_up_qubit(prepared_sites), self.get_color_qubit(prepared_sites))

    def get_up_qubit(self, site: int) -> int:
        """Returns the data qubit that marks an up step at the given site.
        :param site: Index of the site the qubit belongs to.
        :return: Index of the up-step qubit."""
        return 3 * site

    def get_down_qubit(self, site: int) -> int:
        """Returns the data qubit that marks a down step at the given site.
        A Motzkin site may also stand still, so up and down need a qubit each and a flat step leaves both clear.
        :param site: Index of the site the qubit belongs to.
        :return: Index of the down-step qubit."""
        return 3 * site + 1

    def get_color_qubit(self, site: int) -> int:
        """Returns the data qubit holding the color of the step taken at the given site.
        :param site: Index of the site the qubit belongs to.
        :return: Index of the color qubit."""
        return 3 * site + 2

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

    def apply_height_rotations(self, circuit: QuantumCircuit, prepared_sites: int, height_qubits: list[int], up_angles: ndarray[float],
                               down_angles: ndarray[float]):
        """Synthesizes branch rotations controlled by a binary height register, conditioning the down step on a half-angle CX sandwich.
        :param circuit: Circuit receiving the rotations.
        :param prepared_sites: Number of sites already prepared, which is zero before the walk has taken any step.
        :param height_qubits: Counter qubits holding the height this site starts from.
        :param up_angles: Up-step angles indexed by each reachable height.
        :param down_angles: Conditional down-step angles indexed by each reachable height."""
        apply_uniformly_controlled_ry_prefix(circuit, up_angles, height_qubits, self.get_up_qubit(prepared_sites))
        if down_angles.size <= 1:
            return
        half_down_angles = down_angles / 2
        apply_uniformly_controlled_ry_prefix(circuit, half_down_angles, height_qubits, self.get_down_qubit(prepared_sites))
        circuit.cx(self.get_up_qubit(prepared_sites), self.get_down_qubit(prepared_sites))
        apply_uniformly_controlled_ry_prefix(circuit, half_down_angles, height_qubits, self.get_down_qubit(prepared_sites))
        circuit.cx(self.get_up_qubit(prepared_sites), self.get_down_qubit(prepared_sites))

    def update_binary_height(self, circuit: QuantumCircuit, prepared_sites: int, height_qubits: list[int], borrowed_ancillas: list[int]):
        """Updates a binary height counter by +1 on up and -1 on down.
        :param circuit: Circuit receiving the counter update.
        :param prepared_sites: Number of sites already prepared, which is zero before the walk has taken any step.
        :param height_qubits: Counter qubits wide enough for the height this site starts from and the one it leaves.
        :param borrowed_ancillas: Clean temporary qubits available for carry computation."""
        for qubit in height_qubits:
            circuit.cx(self.get_down_qubit(prepared_sites), qubit)
        circuit.cx(self.get_up_qubit(prepared_sites), self.get_down_qubit(prepared_sites))
        controlled_counter_step(circuit, self.get_down_qubit(prepared_sites), height_qubits, borrowed_ancillas)
        circuit.cx(self.get_up_qubit(prepared_sites), self.get_down_qubit(prepared_sites))
        for qubit in height_qubits:
            circuit.cx(self.get_down_qubit(prepared_sites), qubit)


class MotzkinAncillaPrep(ColoredMotzkinPrep, ABC):
    """Shares the binary height-counter and branch-rotation implementations used by ancillary preparations."""

    def prepare(self, num_sites: int) -> QuantumCircuit:
        """Builds an exact circuit through the common binary-height preparation flow.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :return: Quantum circuit preparing the exact colored Motzkin state."""
        counts = self.build_completion_counts(num_sites)
        circuit = QuantumCircuit(3 * num_sites + (num_sites // 2).bit_length())
        return super().prepare_template(circuit, counts)

    def prepare_directions(self, circuit: QuantumCircuit, counts: list[list[int]], prepared_sites: int):
        """Builds reachable-height angle tables and delegates their target-specific synthesis.
        :param circuit: Circuit receiving the direction preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param prepared_sites: Number of sites already prepared, which is zero before the walk has taken any step."""
        num_sites = len(counts) - 1
        current_max_height = self.get_max_height(num_sites, prepared_sites)
        height_qubits = self.get_height_qubits(3, num_sites, prepared_sites)
        sites_left = num_sites - prepared_sites
        up_angles = np.array([self.up_step_angle(counts, sites_left, height) for height in range(current_max_height + 1)])
        down_angles = np.array([self.down_step_angle(counts, sites_left, height) for height in range(current_max_height + 1)])
        self.apply_height_rotations(circuit, prepared_sites, height_qubits, up_angles, down_angles)

    def update_registers(self, circuit: QuantumCircuit, counts: list[list[int]], prepared_sites: int):
        """Updates the binary height counter and target-specific color stack.
        :param circuit: Circuit receiving the register update.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param prepared_sites: Number of sites already prepared, which is zero before the walk has taken any step."""
        num_sites = len(counts) - 1
        self.update_height(circuit, num_sites, prepared_sites)
        self.update_stack(circuit, num_sites, prepared_sites)

    def update_height(self, circuit: QuantumCircuit, num_sites: int, prepared_sites: int):
        """Applies the shared bidirectional binary-counter update.
        :param circuit: Circuit receiving the height update.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :param prepared_sites: Number of sites already prepared, which is zero before the walk has taken any step."""
        # The step runs on whichever is wider: the counter holding the height this site starts from, or the one it leaves.
        height_qubits = max(self.get_height_qubits(3, num_sites, prepared_sites), self.get_height_qubits(3, num_sites, prepared_sites + 1), key=len)
        self.update_binary_height(circuit, prepared_sites, height_qubits, self.get_borrowable_qubits(3, num_sites, prepared_sites))

    @abstractmethod
    def update_stack(self, circuit: QuantumCircuit, num_sites: int, prepared_sites: int):
        """Applies the target-specific color-stack update for one site.
        :param circuit: Circuit receiving the stack update.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :param prepared_sites: Number of sites already prepared, which is zero before the walk has taken any step."""

    def finalize_registers(self, circuit: QuantumCircuit, num_sites: int):
        """Writes the final forced down step and returns the height counter to zero.
        :param circuit: Circuit receiving the final operations.
        :param num_sites: Number of spin-2 sites in the Motzkin chain."""
        # A one-site chain never leaves height zero, so it carries no counter, nothing to do.
        if num_sites == 1:
            return
        # Otherwise, one site is left, so the counter is down to the single bit.
        height_qubit = self.get_height_qubits(3, num_sites, num_sites - 1)[0]
        circuit.cx(height_qubit, self.get_down_qubit(num_sites - 1))
        circuit.cx(self.get_down_qubit(num_sites - 1), height_qubit)


class MotzkinQubitPrep(ColoredMotzkinPrep):
    """Prepares colored Motzkin states with no ancillary qubits.
    Reading a height out of the packed color stack costs a multiplexor over the whole stack window, which widens with the
    chain. This target avoids that by keeping the same binary height counter as MotzkinAncillaPrep, borrowed from the
    data qubits of the sites not yet prepared, which are still zero. The counter is only as
    wide as the current height bound, narrow at both ends of the chain and logarithmic in the middle, so it keeps fitting
    into the free band long after a full-width register would not. Once the band finally closes, near the end of the
    chain, the counter is returned to zero against the stack sentinel and the last few sites read the height from the
    stack, where the window is short enough for the multiplexor to be cheap."""

    def get_stack_qubits(self, qubits_per_site: int, num_sites: int, prepared_sites: int) -> list[int]:
        """Adds the slot the sentinel occupies below the colors.
        This target has no counter to read the height from, so it marks the height with a sentinel sitting one index
        past the colors, which extends the stack by exactly one slot at every site.
        :param qubits_per_site: Number of qubits encoding one site.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :param prepared_sites: Number of sites already prepared, which is zero before the walk has taken any step.
        :return: Stack qubits from the top down, one for every index a color or the sentinel can occupy."""
        # No need in stack, reuse parent implementation
        if num_sites == 1:
            return super().get_stack_qubits(qubits_per_site, num_sites, prepared_sites)

        # Empty parent stack, so we request the next site's stack, which becomes this site's sentinel.
        if prepared_sites == 0:
            return super().get_stack_qubits(qubits_per_site, num_sites, prepared_sites + 1)

        stack_qubits = super().get_stack_qubits(qubits_per_site, num_sites, prepared_sites)
        return stack_qubits + [stack_qubits[-1] - 1]

    def prepare(self, num_sites: int) -> QuantumCircuit:
        """Builds a qubit-optimized exact circuit on exactly three qubits per site.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :return: Quantum circuit preparing the exact colored Motzkin state."""
        qc = QuantumCircuit(3 * num_sites)
        return super().prepare_template(qc, self.build_completion_counts(num_sites))

    def initialize_registers(self, circuit: QuantumCircuit):
        """Initializes the stack sentinel representing height zero.
        :param circuit: Circuit receiving the initialization."""
        num_sites = circuit.num_qubits // 3
        # A one-site chain never leaves height zero, so it keeps no stack and needs no sentinel to mark that height.
        if num_sites == 1:
            return
        circuit.x(self.get_stack_qubits(3, num_sites, 0)[0])

    def prepare_directions(self, circuit: QuantumCircuit, counts: list[list[int]], prepared_sites: int):
        """Prepares branch amplitudes from the borrowed height counter, or from the sentinel stack once the counter is gone.
        :param circuit: Circuit receiving the direction preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param prepared_sites: Number of sites already prepared, which is zero before the walk has taken any step."""
        num_sites = len(counts) - 1
        current_max_height = min(site, num_sites - site)
        num_state_qubits = 3 * num_sites
        sites_left = num_sites - site
        stack_window = [num_state_qubits - 1 - stack_index for stack_index in range(current_max_height + 1)]
        has_borrow_room = num_state_qubits - 2 - 2 * current_max_height >= 3 * (site + 1)
        if has_borrow_room and current_max_height >= 6:
            no_bits_above = [num_state_qubits - 2 - current_max_height - stack_index for stack_index in range(current_max_height + 1)]
            circuit.x(no_bits_above[current_max_height])
            for height in range(current_max_height - 1, -1, -1):
                circuit.append(XGate().control(2, ctrl_state=0b01), [no_bits_above[height + 1], stack_window[height + 1], no_bits_above[height]])
            for height in range(current_max_height + 1):
                angles = np.zeros(4)
                angles[3] = self.up_step_angle(counts, sites_left, height)
                apply_uniformly_controlled_ry_full(circuit, angles, [stack_window[height], no_bits_above[height]], 3 * site)
            for height in range(1, current_max_height + 1):
                angles = np.zeros(8)
                angles[3] = self.down_step_angle(counts, sites_left, height)
                apply_uniformly_controlled_ry_full(circuit, angles, [stack_window[height], no_bits_above[height], 3 * site], 3 * site + 1)
            for height in range(current_max_height):
                circuit.append(XGate().control(2, ctrl_state=0b01), [no_bits_above[height + 1], stack_window[height + 1], no_bits_above[height]])
            circuit.x(no_bits_above[current_max_height])
            return

        up_angles = np.zeros(2 ** (current_max_height + 1))
        for stack_value in range(1, up_angles.size):
            up_angles[stack_value] = self.up_step_angle(counts, sites_left, stack_value.bit_length() - 1)
        apply_uniformly_controlled_ry_full(circuit, up_angles, stack_window, 3 * site)
        down_angles = np.zeros(2 ** (current_max_height + 2))
        for stack_value in range(1, up_angles.size):
            down_angles[stack_value] = self.down_step_angle(counts, sites_left, stack_value.bit_length() - 1)
        apply_uniformly_controlled_ry_full(circuit, down_angles, stack_window + [3 * site], 3 * site + 1)

    def update_registers(self, circuit: QuantumCircuit, counts: list[list[int]], site: int):
        """Updates the sentinel stack, this target's only register, with exact controlled shifts.
        :param circuit: Circuit receiving the stack update.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param site: Index of the site being prepared."""
        num_sites = len(counts) - 1
        num_state_qubits = 3 * num_sites
        current_max_height = min(site, num_sites - site)
        max_prepush_stack_top = min(site, num_sites - site - 2)
        for stack_index in range(max_prepush_stack_top, -1, -1):
            circuit.cswap(3 * site, num_state_qubits - 1 - stack_index, num_state_qubits - 2 - stack_index)
        circuit.ccx(3 * site, 3 * site + 2, num_state_qubits - 1)
        if current_max_height >= 1:
            circuit.ccx(3 * site + 1, num_state_qubits - 1, 3 * site + 2)
            circuit.ccx(3 * site + 1, 3 * site + 2, num_state_qubits - 1)
            for stack_index in range(current_max_height):
                circuit.cswap(3 * site + 1, num_state_qubits - 1 - stack_index, num_state_qubits - 2 - stack_index)

    def finalize_registers(self, circuit: QuantumCircuit, num_sites: int):
        """Converts the final sentinel encoding into the forced last site.
        :param circuit: Circuit receiving the final operations.
        :param num_sites: Number of spin-2 sites in the Motzkin chain."""
        circuit.x(3 * num_sites - 2)
        circuit.cx(3 * num_sites - 2, 3 * num_sites - 1)
        circuit.x(3 * num_sites - 2)


class MotzkinCXPrep(MotzkinAncillaPrep):
    """Prepares an exact colored Motzkin state while minimizing CX count."""

    def update_stack(self, circuit: QuantumCircuit, num_sites: int, site: int):
        """Pushes or pops one color with CX-efficient relative-phase gates.
        :param circuit: Circuit receiving the stack update.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :param site: Index of the site being prepared."""
        stack_qubits, site_max_height, site_max_increasable_height = self.get_stack_qubits(3, num_sites, site)
        self.push_color_stack(circuit, 3 * site, 3 * site + 2, stack_qubits[:site_max_increasable_height + 1])
        self.pop_color_stack(circuit, 3 * site + 1, 3 * site + 2, stack_qubits[:site_max_height])

    def push_color_stack(self, circuit: QuantumCircuit, control: int, color_qubit: int, stack_qubits: list[int]):
        """Pushes a binary color onto a packed stack through relative-phase gates.
        :param circuit: Circuit receiving the push.
        :param control: Qubit enabling the push.
        :param color_qubit: Qubit whose color is copied to the stack top.
        :param stack_qubits: Stack qubits with the top first."""
        for index in range(len(stack_qubits) - 2, -1, -1):
            rp_cswap(circuit, control, stack_qubits[index], stack_qubits[index + 1])
        rp_ccx(circuit, control, color_qubit, stack_qubits[0])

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

    def update_stack(self, circuit: QuantumCircuit, num_sites: int, site: int):
        """Applies merged reversal layers for both possible stack directions.
        :param circuit: Circuit receiving the stack update.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :param site: Index of the site being prepared."""
        stack_qubits = self.get_stack_qubits(3, num_sites, site)[0]
        # Reversing the stack serves push and pop alike, so it runs once controlled on the site taking any step.
        circuit.cx(3 * site, 3 * site + 1)
        apply_controlled_reversal(circuit, 3 * site + 1, stack_qubits)
        circuit.cx(3 * site, 3 * site + 1)
        # Reversing the stack without its top completes the push.
        apply_controlled_reversal(circuit, 3 * site, stack_qubits[1:])
        # Reversing it with the color completes the pop.
        apply_controlled_reversal(circuit, 3 * site + 1, [3 * site + 2] + stack_qubits)
        # Writes color to the stack if up step
        circuit.ccx(3 * site, 3 * site + 2, 3 * num_sites - 1)


class ColoredFredkinPrep(TwoColorPrep, ABC):
    """Prepares 2-colored Fredkin (Dyck) states through a target-specific template."""

    def prepare_color(self, circuit: QuantumCircuit, site: int):
        """Prepares the binary color qubit for a Fredkin up step.
        :param circuit: Circuit receiving the color preparation.
        :param site: Index of the Fredkin site being prepared."""
        circuit.ch(2 * site, 2 * site + 1)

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

    def prepare(self, num_sites: int) -> QuantumCircuit:
        """Builds an exact circuit through the common binary-height preparation flow.
        :param num_sites: Even number of sites in the Fredkin chain.
        :return: Quantum circuit preparing the exact colored Fredkin state."""
        assert num_sites >= 2 and num_sites % 2 == 0, "Fredkin words exist only for even num_sites"
        counts = self.build_completion_counts(num_sites)
        circuit = QuantumCircuit(2 * num_sites + max(1, (num_sites // 2).bit_length()))
        return super().prepare_template(circuit, counts)

    def prepare_directions(self, circuit: QuantumCircuit, counts: list[list[int]], site: int):
        """Builds the reachable up-step angle table and delegates its target-specific synthesis.
        :param circuit: Circuit receiving the direction preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param site: Index of the site being prepared."""
        num_sites = len(counts) - 1
        current_max_height = min(site, num_sites - site)
        active_height_qubits = list(range(2 * num_sites, 2 * num_sites + current_max_height.bit_length()))
        sites_left = num_sites - site
        up_angles = np.array([self.up_step_angle(counts, sites_left, height) for height in range(current_max_height + 1)])
        self.apply_height_rotations(circuit, site, active_height_qubits, up_angles)

    def apply_height_rotations(self, circuit: QuantumCircuit, site: int, active_height_qubits: list[int], up_angles: ndarray[float]):
        """Synthesizes the up-step rotation with a prefix multiplexor over the parity-strided reachable heights.
        :param circuit: Circuit receiving the rotation.
        :param site: Index of the site being prepared.
        :param active_height_qubits: Counter qubits that can be active before the site.
        :param up_angles: Up-step angles indexed by each reachable height."""
        apply_uniformly_controlled_ry_prefix(circuit, up_angles[site % 2::2], active_height_qubits[1:], 2 * site)

    def update_registers(self, circuit: QuantumCircuit, counts: list[list[int]], site: int):
        """Updates the binary height counter and target-specific color stack.
        :param circuit: Circuit receiving the register update.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param site: Index of the site being prepared."""
        num_sites = len(counts) - 1
        self.update_height(circuit, num_sites, site)
        self.update_stack(circuit, num_sites, site)

    def update_height(self, circuit: QuantumCircuit, num_sites: int, site: int):
        """Increments the height counter on an up step and decrements it on a down step.
        :param circuit: Circuit receiving the height update.
        :param num_sites: Number of sites in the Fredkin chain.
        :param site: Index of the site being prepared."""
        current_max_height = min(site, num_sites - site)
        num_state_qubits = 2 * num_sites
        clean_tail = list(range(2 * (site + 1), num_state_qubits - min(site + 1, num_sites - site)))
        outgoing_height_qubits = list(range(num_state_qubits, num_state_qubits + min(site + 1, num_sites - site - 1).bit_length()))
        controlled_counter_step(circuit, 2 * site, outgoing_height_qubits, clean_tail, 1)
        if current_max_height >= 1:
            circuit.x(2 * site)
            controlled_counter_step(circuit, 2 * site, list(range(num_state_qubits, num_state_qubits + current_max_height.bit_length())), clean_tail, -1)
            circuit.x(2 * site)

    def update_stack(self, circuit: QuantumCircuit, num_sites: int, site: int):
        """Pushes one color on an up step and pops one on a down step through merged reversal layers.
        :param circuit: Circuit receiving the stack update.
        :param num_sites: Number of sites in the Fredkin chain.
        :param site: Index of the site being prepared."""
        stack_qubits = self.get_stack_qubits(2, num_sites, site)[0]
        # A Fredkin site always steps, so the reversal shared by push and pop needs no control.
        for index in range(len(stack_qubits) // 2):
            circuit.swap(stack_qubits[index], stack_qubits[-1 - index])
        # Reversing the stack without its top completes the push; reversing it with the color completes the pop.
        apply_controlled_reversal(circuit, 2 * site, stack_qubits[1:])
        circuit.x(2 * site)
        apply_controlled_reversal(circuit, 2 * site, [2 * site + 1] + stack_qubits)
        circuit.x(2 * site)
        circuit.ccx(2 * site, 2 * site + 1, 2 * num_sites - 1)

    def finalize_registers(self, circuit: QuantumCircuit, num_sites: int):
        """Clears the deterministic final height-counter bit.
        :param circuit: Circuit receiving the final operation.
        :param num_sites: Number of sites in the Fredkin chain."""
        circuit.x(2 * num_sites)


class FredkinQubitPrep(ColoredFredkinPrep):
    """Prepares colored Fredkin states with no ancillary qubits."""

    def prepare(self, num_sites: int) -> QuantumCircuit:
        """Builds a qubit-optimized exact circuit on exactly two qubits per site.
        :param num_sites: Even number of sites in the Fredkin chain.
        :return: Quantum circuit preparing the exact colored Fredkin state."""
        assert num_sites >= 2 and num_sites % 2 == 0, "Fredkin words exist only for even num_sites"
        return super().prepare_template(QuantumCircuit(2 * num_sites), self.build_completion_counts(num_sites))

    def initialize_registers(self, circuit: QuantumCircuit):
        """Initializes the stack sentinel representing height zero.
        :param circuit: Circuit receiving the initialization."""
        circuit.x(circuit.num_qubits - 1)

    def prepare_directions(self, circuit: QuantumCircuit, counts: list[list[int]], site: int):
        """Prepares the up-step amplitude from the sentinel stack height encoding.
        :param circuit: Circuit receiving the direction preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param site: Index of the site being prepared."""
        num_sites = len(counts) - 1
        current_max_height = min(site, num_sites - site)
        num_state_qubits = 2 * num_sites
        sites_left = num_sites - site
        stack_window = [num_state_qubits - 1 - stack_index for stack_index in range(current_max_height + 1)]
        has_borrow_room = num_state_qubits - 2 - 2 * current_max_height >= 2 * (site + 1)
        if has_borrow_room and current_max_height >= 6:
            no_bits_above = [num_state_qubits - 2 - current_max_height - stack_index for stack_index in range(current_max_height + 1)]
            circuit.x(no_bits_above[current_max_height])
            for height in range(current_max_height - 1, -1, -1):
                circuit.append(XGate().control(2, ctrl_state=0b01), [no_bits_above[height + 1], stack_window[height + 1], no_bits_above[height]])
            for height in range(current_max_height + 1):
                angles = np.zeros(4)
                angles[3] = self.up_step_angle(counts, sites_left, height)
                apply_uniformly_controlled_ry_full(circuit, angles, [stack_window[height], no_bits_above[height]], 2 * site)
            for height in range(current_max_height):
                circuit.append(XGate().control(2, ctrl_state=0b01), [no_bits_above[height + 1], stack_window[height + 1], no_bits_above[height]])
            circuit.x(no_bits_above[current_max_height])
            return
        up_angles = np.zeros(2 ** (current_max_height + 1))
        for stack_value in range(1, up_angles.size):
            up_angles[stack_value] = self.up_step_angle(counts, sites_left, stack_value.bit_length() - 1)
        apply_uniformly_controlled_ry_full(circuit, up_angles, stack_window, 2 * site)

    def update_registers(self, circuit: QuantumCircuit, counts: list[list[int]], site: int):
        """Updates the sentinel stack, this target's only register, with exact controlled shifts.
        :param circuit: Circuit receiving the stack update.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param site: Index of the site being prepared."""
        num_sites = len(counts) - 1
        num_state_qubits = 2 * num_sites
        current_max_height = min(site, num_sites - site)
        max_prepush_stack_top = min(site, num_sites - site - 2)
        for stack_index in range(max_prepush_stack_top, -1, -1):
            circuit.cswap(2 * site, num_state_qubits - 1 - stack_index, num_state_qubits - 2 - stack_index)
        circuit.ccx(2 * site, 2 * site + 1, num_state_qubits - 1)
        if current_max_height >= 1:
            circuit.x(2 * site)
            if site == num_sites - 2:
                # The full stack reaches the current color qubit only here; pop it as a three-cycle.
                circuit.cswap(2 * site, 2 * site + 1, num_state_qubits - 1)
                circuit.cswap(2 * site, num_state_qubits - 2, num_state_qubits - 1)
            else:
                circuit.ccx(2 * site, num_state_qubits - 1, 2 * site + 1)
                circuit.ccx(2 * site, 2 * site + 1, num_state_qubits - 1)
                for stack_index in range(current_max_height):
                    circuit.cswap(2 * site, num_state_qubits - 1 - stack_index, num_state_qubits - 2 - stack_index)
            circuit.x(2 * site)

    def finalize_registers(self, circuit: QuantumCircuit, num_sites: int):
        """Converts the final sentinel encoding into the forced last down step.
        :param circuit: Circuit receiving the final operations.
        :param num_sites: Number of sites in the Fredkin chain."""
        circuit.x(2 * num_sites - 2)


