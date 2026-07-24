"""Defines the complete colored-walk state-preparation hierarchy and its circuit primitives."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy import ndarray
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import RCCXGate, XGate
from qiskit.quantum_info import Statevector

from spin_chain_state_prep.common import apply_prefix_uniformly_controlled_ry
from spin_chain_state_prep.common import apply_uniformly_controlled_ry, controlled_counter_step, rp_ccx, rp_cswap

__all__ = ["get_fredkin_circuit", "get_motzkin_circuit"]


def get_motzkin_circuit(num_sites: int, optimization_target: str, **options: object) -> QuantumCircuit:
    """Builds a Motzkin state-preparation circuit for an optimization target.
    :param num_sites: Number of spin-2 sites in the Motzkin chain.
    :param optimization_target: Optimization target chosen from qubits, cx, or depth.
    :param options: Target-specific preparation arguments.
    :return: Quantum circuit produced by the corresponding preparation class."""
    return {"qubits": MotzkinQubitPrep(), "cx": MotzkinCXPrep(), "depth": MotzkinDepthPrep()}[optimization_target].prepare(num_sites, **options)


def get_fredkin_circuit(num_sites: int) -> QuantumCircuit:
    """Builds an exact 2-colored Fredkin state-preparation circuit.
    :param num_sites: Even number of sites in the Fredkin chain.
    :return: Quantum circuit preparing the 2-colored Fredkin state."""
    return ColoredFredkinPrep().prepare(num_sites)


class WalkStatePrep(ABC):
    """Prepares colored walk states through a family- and target-specific template."""

    def prepare_template(self, circuit: QuantumCircuit, counts: list[list[int]]) -> QuantumCircuit:
        """Builds a circuit through the common colored-walk preparation flow.
        :param circuit: Target-sized circuit receiving the preparation.
        :param counts: Completion-count table defining the site count and maximum height.
        :return: Quantum circuit preparing the requested colored walk state."""
        num_sites = len(counts) - 1
        self.initialize_registers(circuit)
        for site in range(num_sites - 1):
            self.prepare_site(circuit, counts, site)
        self.finalize_registers(circuit, num_sites)
        return circuit

    def initialize_registers(self, circuit: QuantumCircuit):
        """Leaves work registers in their zero-initialized state.
        :param circuit: Circuit whose work registers remain zero initialized."""

    def prepare_site(self, circuit: QuantumCircuit, counts: list[list[int]], site: int):
        """Prepares one site and updates the walk registers.
        :param circuit: Circuit receiving the site preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param site: Index of the site being prepared."""
        num_sites = len(counts) - 1
        max_height = len(counts[0]) - 2
        self.prepare_directions(circuit, counts, site)
        self.prepare_color(circuit, site)
        self.update_registers(circuit, num_sites, max_height, site)

    @abstractmethod
    def prepare_directions(self, circuit: QuantumCircuit, counts: list[list[int]], site: int):
        """Prepares family-specific direction degrees of freedom for one site.
        :param circuit: Circuit receiving the direction preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param site: Index of the site being prepared."""

    @abstractmethod
    def prepare_color(self, circuit: QuantumCircuit, site: int):
        """Prepares family-specific color degrees of freedom for one site.
        :param circuit: Circuit receiving the color preparation.
        :param site: Index of the site being prepared."""

    @abstractmethod
    def update_registers(self, circuit: QuantumCircuit, num_sites: int, max_height: int, site: int):
        """Updates family-specific height and color-stack registers.
        :param circuit: Circuit receiving the register update.
        :param num_sites: Number of sites in the walk.
        :param max_height: Maximum included walk height.
        :param site: Index of the site being prepared."""

    @abstractmethod
    def finalize_registers(self, circuit: QuantumCircuit, num_sites: int):
        """Finalizes the last site and cleans family-specific work registers.
        :param circuit: Circuit receiving the final operations.
        :param num_sites: Number of sites in the walk."""

    @staticmethod
    def prepare_walk_state_info(circuit: QuantumCircuit, num_sites: int, num_data_qubits: int, num_words: int,
                                target_indices: list[int]) -> dict[str, int | float]:
        """Transpiles a walk circuit and optionally verifies its statevector.
        :param circuit: State-preparation circuit with data qubits before ancillas.
        :param num_sites: Number of sites, recorded in the report.
        :param num_data_qubits: Number of data qubits holding the prepared state.
        :param num_words: Number of words in the target superposition.
        :param target_indices: Target basis indices, or None to skip verification.
        :return: Circuit resources and optional verification data."""
        info = {"num_sites": num_sites, "qubits": circuit.num_qubits, "ancillas": circuit.num_qubits - num_data_qubits, "num_words": num_words}
        transpiled_circuit = transpile(circuit, basis_gates=["cx", "rz", "sx", "x"], optimization_level=3)
        info["cx"] = transpiled_circuit.count_ops().get("cx", 0)
        info["depth"] = transpiled_circuit.depth()
        if target_indices is not None:
            indices = np.array(target_indices, dtype=np.int64)
            assert len(indices) == num_words
            target_state = np.zeros(2 ** circuit.num_qubits, dtype=np.float64)
            target_state[indices] = 1 / np.sqrt(num_words)
            state = Statevector(transpiled_circuit).data
            info["fidelity"] = abs(np.conj(state) @ target_state) ** 2
            info["leak"] = 1 - float(np.sum(np.abs(state[indices]) ** 2))
        return info


class TwoColorPrep(WalkStatePrep, ABC):
    """Provides packed one-qubit color-stack operations for two-color walk implementations."""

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
        """Pops a binary color from a packed stack through relative-phase gates.
        :param circuit: Circuit receiving the pop.
        :param control: Qubit enabling the pop.
        :param color_qubit: Qubit receiving the top color.
        :param stack_qubits: Stack qubits with the top first."""
        rp_cswap(circuit, control, stack_qubits[0], color_qubit)
        for index in range(len(stack_qubits) - 1):
            rp_cswap(circuit, control, stack_qubits[index], stack_qubits[index + 1])


class ColoredMotzkinPrep(TwoColorPrep, ABC):
    """Prepares 2-colored Motzkin states through a target-specific template."""

    def prepare_color(self, circuit: QuantumCircuit, site: int):
        """Prepares the binary color qubit for a Motzkin up step.
        :param circuit: Circuit receiving the color preparation.
        :param site: Index of the Motzkin site being prepared."""
        circuit.ch(3 * site, 3 * site + 2)

    @abstractmethod
    def update_stack(self, circuit: QuantumCircuit, num_sites: int, max_height: int, site: int):
        """Applies the target-specific color-stack update for one site.
        :param circuit: Circuit receiving the stack update.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :param max_height: Maximum bracket height included in the prepared state.
        :param site: Index of the site being prepared."""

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
    def build_completion_counts(num_sites: int, height_cap: int = None) -> list[list[int]]:
        """Builds counts[sites_left][height] for 2-colored Motzkin completions bounded by a maximum height.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :param height_cap: Maximum bracket height, or None to use the largest height reachable by a balanced word.
        :return: Completion-count table indexed by remaining sites and current height."""
        max_height = num_sites // 2 if height_cap is None else height_cap
        counts = [[0] * (max_height + 2) for _ in range(num_sites + 1)]
        counts[0][0] = 1
        for sites_left in range(1, num_sites + 1):
            for height in range(max_height + 1):
                counts[sites_left][height] = counts[sites_left - 1][height]
                if height < max_height:
                    counts[sites_left][height] += 2 * counts[sites_left - 1][height + 1]
                if height:
                    counts[sites_left][height] += counts[sites_left - 1][height - 1]
        return counts

    @staticmethod
    def up_step_angle(counts: list[list[int]], sites_left: int, height: int) -> float:
        """Computes the Ry angle encoding the conditional probability of a colored Motzkin up step.
        :param counts: Motzkin completion-count table.
        :param sites_left: Remaining sites, including the current one.
        :param height: Current bracket height.
        :return: Rotation angle encoding the up-step probability, or zero when the step is impossible."""
        if counts[sites_left][height] == 0 or height == len(counts[0]) - 2:
            return 0
        probability = 2 * counts[sites_left - 1][height + 1] / counts[sites_left][height]
        return 2 * np.arcsin(np.sqrt(min(1, probability)))

    @staticmethod
    def down_step_angle(counts: list[list[int]], sites_left: int, height: int) -> float:
        """Computes the Ry angle encoding a Motzkin down step conditioned on not taking an up step.
        :param counts: Motzkin completion-count table.
        :param sites_left: Remaining sites, including the current one.
        :param height: Current bracket height.
        :return: Rotation angle encoding the conditional down-step probability, or zero when impossible."""
        if height == 0:
            return 0
        total = counts[sites_left - 1][height] + counts[sites_left - 1][height - 1]
        if total == 0:
            return 0
        probability = counts[sites_left - 1][height - 1] / total
        return 2 * np.arcsin(np.sqrt(min(1, probability)))


class MotzkinAncillaPrep(ColoredMotzkinPrep, ABC):
    """Shares the binary height-counter implementation used by ancillary preparations."""

    def prepare(self, num_sites: int) -> QuantumCircuit:
        """Builds an exact circuit through the common binary-height preparation flow.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :return: Quantum circuit preparing the exact colored Motzkin state."""
        counts = self.build_completion_counts(num_sites)
        circuit = QuantumCircuit(3 * num_sites + max(1, (num_sites // 2).bit_length()))
        return super().prepare_template(circuit, counts)

    def prepare_directions(self, circuit: QuantumCircuit, counts: list[list[int]], site: int):
        """Builds reachable-height angle tables and delegates their target-specific synthesis.
        :param circuit: Circuit receiving the direction preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param site: Index of the site being prepared."""
        num_sites = len(counts) - 1
        max_height = len(counts[0]) - 2
        current_max_height = min(site, num_sites - site, max_height)
        num_state_qubits = 3 * num_sites
        height_qubits = list(range(num_state_qubits, num_state_qubits + max(1, max_height.bit_length())))
        active_height_qubits = height_qubits[:current_max_height.bit_length()]
        sites_left = num_sites - site
        up_angles = np.array([self.up_step_angle(counts, sites_left, height) for height in range(current_max_height + 1)])
        down_angles = np.array([self.down_step_angle(counts, sites_left, height) for height in range(current_max_height + 1)])
        self.apply_height_rotations(circuit, site, active_height_qubits, up_angles, down_angles)

    @abstractmethod
    def apply_height_rotations(self, circuit: QuantumCircuit, site: int, active_height_qubits: list[int],
                               up_angles: ndarray[float], down_angles: ndarray[float]):
        """Synthesizes branch rotations controlled by a binary height register.
        :param circuit: Circuit receiving the rotations.
        :param site: Index of the site being prepared.
        :param active_height_qubits: Counter qubits that can be active before the site.
        :param up_angles: Up-step angles indexed by each reachable height.
        :param down_angles: Conditional down-step angles indexed by each reachable height."""

    def update_registers(self, circuit: QuantumCircuit, num_sites: int, max_height: int, site: int):
        """Updates the binary height counter and target-specific color stack.
        :param circuit: Circuit receiving the register update.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :param max_height: Maximum reachable bracket height.
        :param site: Index of the site being prepared."""
        self.update_height(circuit, num_sites, max_height, site)
        self.update_stack(circuit, num_sites, max_height, site)

    def update_height(self, circuit: QuantumCircuit, num_sites: int, max_height: int, site: int):
        """Applies the shared bidirectional binary-counter update.
        :param circuit: Circuit receiving the height update.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :param max_height: Maximum reachable bracket height.
        :param site: Index of the site being prepared."""
        current_max_height = min(site, num_sites - site, max_height)
        num_state_qubits = 3 * num_sites
        height_qubits = list(range(num_state_qubits, num_state_qubits + max(1, max_height.bit_length())))
        outgoing_height_qubits = height_qubits[:min(max_height, site + 1, num_sites - site - 1).bit_length()]
        active_height_qubits = height_qubits[:current_max_height.bit_length()]
        stack_span = min(max_height, site + 1, num_sites - site)
        clean_tail = list(range(3 * (site + 1), num_state_qubits - stack_span))
        self.update_binary_height(circuit, 3 * site, 3 * site + 1, outgoing_height_qubits, active_height_qubits, clean_tail)

    def update_binary_height(self, circuit: QuantumCircuit, up_control: int, down_control: int, outgoing_height_qubits: list[int],
                             active_height_qubits: list[int], borrowed_ancillas: list[int]):
        """Updates a binary height counter by +1 on up and -1 on down.
        :param circuit: Circuit receiving the counter update.
        :param up_control: Qubit indicating an up step.
        :param down_control: Qubit indicating a down step.
        :param outgoing_height_qubits: Counter qubits needed after the current step.
        :param active_height_qubits: Counter qubits active before the current step.
        :param borrowed_ancillas: Clean temporary qubits available for carry computation."""
        if not active_height_qubits:
            self.apply_controlled_increment(circuit, up_control, outgoing_height_qubits, borrowed_ancillas)
            return
        updated_height_qubits = outgoing_height_qubits if len(outgoing_height_qubits) >= len(active_height_qubits) else active_height_qubits
        for qubit in updated_height_qubits:
            circuit.cx(down_control, qubit)
        circuit.cx(up_control, down_control)
        self.apply_controlled_increment(circuit, down_control, updated_height_qubits, borrowed_ancillas)
        circuit.cx(up_control, down_control)
        for qubit in updated_height_qubits:
            circuit.cx(down_control, qubit)

    @abstractmethod
    def apply_controlled_increment(self, circuit: QuantumCircuit, control: int, register_qubits: list[int], borrowed_ancillas: list[int]):
        """Applies a target-specific controlled increment.
        :param circuit: Circuit receiving the controlled increment.
        :param control: Qubit enabling the increment.
        :param register_qubits: Register qubits in little-endian order.
        :param borrowed_ancillas: Clean temporary qubits available for carry computation."""

    def finalize_registers(self, circuit: QuantumCircuit, num_sites: int):
        """Writes the final forced down step and returns the height counter to zero.
        :param circuit: Circuit receiving the final operations.
        :param num_sites: Number of spin-2 sites in the Motzkin chain."""
        num_state_qubits = 3 * num_sites
        circuit.cx(num_state_qubits, 3 * num_sites - 2)
        circuit.cx(3 * num_sites - 2, num_state_qubits)


class MotzkinQubitPrep(ColoredMotzkinPrep):
    """Prepares colored Motzkin states with no ancillary qubits."""

    def prepare(self, num_sites: int, height_cap: int = None) -> QuantumCircuit:
        """Builds a qubit-optimized exact or height-capped circuit.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :param height_cap: Maximum bracket height included, or None for the exact state.
        :return: Quantum circuit preparing the requested colored Motzkin state."""
        return super().prepare_template(QuantumCircuit(3 * num_sites), self.build_completion_counts(num_sites, height_cap))

    def initialize_registers(self, circuit: QuantumCircuit):
        """Initializes the stack sentinel representing height zero.
        :param circuit: Circuit receiving the initialization."""
        circuit.x(circuit.num_qubits - 1)

    def prepare_directions(self, circuit: QuantumCircuit, counts: list[list[int]], site: int):
        """Prepares branch amplitudes from the sentinel stack height encoding.
        :param circuit: Circuit receiving the direction preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param site: Index of the site being prepared."""
        num_sites = len(counts) - 1
        max_height = len(counts[0]) - 2
        current_max_height = min(site, num_sites - site, max_height)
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
                apply_uniformly_controlled_ry(circuit, angles, [stack_window[height], no_bits_above[height]], 3 * site)
            for height in range(1, current_max_height + 1):
                angles = np.zeros(8)
                angles[3] = self.down_step_angle(counts, sites_left, height)
                apply_uniformly_controlled_ry(circuit, angles, [stack_window[height], no_bits_above[height], 3 * site], 3 * site + 1)
            for height in range(current_max_height):
                circuit.append(XGate().control(2, ctrl_state=0b01), [no_bits_above[height + 1], stack_window[height + 1], no_bits_above[height]])
            circuit.x(no_bits_above[current_max_height])
            return

        up_angles = np.zeros(2 ** (current_max_height + 1))
        for stack_value in range(1, up_angles.size):
            up_angles[stack_value] = self.up_step_angle(counts, sites_left, stack_value.bit_length() - 1)
        apply_uniformly_controlled_ry(circuit, up_angles, stack_window, 3 * site)
        down_angles = np.zeros(2 ** (current_max_height + 2))
        for stack_value in range(1, up_angles.size):
            down_angles[stack_value] = self.down_step_angle(counts, sites_left, stack_value.bit_length() - 1)
        apply_uniformly_controlled_ry(circuit, down_angles, stack_window + [3 * site], 3 * site + 1)

    def update_registers(self, circuit: QuantumCircuit, num_sites: int, max_height: int, site: int):
        """Updates the stack-encoded height and color stack together.
        :param circuit: Circuit receiving the stack update.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :param max_height: Maximum bracket height included in the prepared state.
        :param site: Index of the site being prepared."""
        self.update_stack(circuit, num_sites, max_height, site)

    def update_stack(self, circuit: QuantumCircuit, num_sites: int, max_height: int, site: int):
        """Updates the sentinel stack with exact controlled shifts.
        :param circuit: Circuit receiving the stack update.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :param max_height: Maximum bracket height included in the prepared state.
        :param site: Index of the site being prepared."""
        num_state_qubits = 3 * num_sites
        current_max_height = min(site, num_sites - site, max_height)
        max_prepush_stack_top = min(site, num_sites - site - 2, max_height - 1)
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

    @classmethod
    def fidelity_of_cap(cls: type[MotzkinQubitPrep], num_sites: int, height_cap: int) -> float:
        """Computes the exact fidelity |<capped|full>|^2 = M_cap / M against the full Motzkin state.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :param height_cap: Maximum bracket height kept, or None for the exact state.
        :return: Analytic fidelity of the capped uniform superposition."""
        if height_cap is None or height_cap >= num_sites // 2:
            return 1
        return cls.build_completion_counts(num_sites, height_cap)[num_sites][0] / cls.build_completion_counts(num_sites)[num_sites][0]


class MotzkinCXPrep(MotzkinAncillaPrep):
    """Prepares an exact colored Motzkin state while minimizing CX count."""

    def apply_height_rotations(self, circuit: QuantumCircuit, site: int, active_height_qubits: list[int], up_angles: ndarray[float],
                               down_angles: ndarray[float]):
        """Applies do-not-care-aware Gray-code branch multiplexors.
        :param circuit: Circuit receiving the rotations.
        :param site: Index of the site being prepared.
        :param active_height_qubits: Counter qubits that can be active before the site.
        :param up_angles: Up-step angles indexed by each reachable height.
        :param down_angles: Conditional down-step angles indexed by each reachable height."""
        table_size = 2 ** len(active_height_qubits)
        padded_up_angles = np.zeros(table_size)
        padded_up_angles[:up_angles.size] = up_angles
        care_up = np.zeros(table_size, dtype=bool)
        care_up[:up_angles.size] = True
        apply_uniformly_controlled_ry(circuit, padded_up_angles, active_height_qubits, 3 * site, care=care_up)

        padded_down_angles = np.zeros(2 * table_size)
        padded_down_angles[:down_angles.size] = down_angles
        care_down = np.zeros(2 * table_size, dtype=bool)
        care_down[:down_angles.size] = True
        care_down[table_size:table_size + down_angles.size] = True
        apply_uniformly_controlled_ry(circuit, padded_down_angles, active_height_qubits + [3 * site], 3 * site + 1, care=care_down)

    def apply_controlled_increment(self, circuit: QuantumCircuit, control: int, register_qubits: list[int], borrowed_ancillas: list[int]):
        """Applies the CX-optimized controlled increment.
        :param circuit: Circuit receiving the controlled increment.
        :param control: Qubit enabling the increment.
        :param register_qubits: Register qubits in little-endian order.
        :param borrowed_ancillas: Clean temporary qubits available for carry computation."""
        controlled_counter_step(circuit, control, register_qubits, borrowed_ancillas)

    def update_stack(self, circuit: QuantumCircuit, num_sites: int, max_height: int, site: int):
        """Pushes or pops one color with CX-efficient relative-phase gates.
        :param circuit: Circuit receiving the stack update.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :param max_height: Maximum reachable bracket height.
        :param site: Index of the site being prepared."""
        num_state_qubits = 3 * num_sites
        current_max_height = min(site, num_sites - site, max_height)
        max_prepush_stack_length = min(site, num_sites - site - 2)
        stack_qubits = [num_state_qubits - 1 - stack_index for stack_index in range(max(current_max_height, max_prepush_stack_length + 1))]
        self.push_color_stack(circuit, 3 * site, 3 * site + 2, stack_qubits[:max_prepush_stack_length + 1])
        if current_max_height >= 1:
            self.pop_color_stack(circuit, 3 * site + 1, 3 * site + 2, stack_qubits[:current_max_height])


class MotzkinDepthPrep(MotzkinAncillaPrep):
    """Prepares an exact colored Motzkin state while minimizing circuit depth."""

    def apply_height_rotations(self, circuit: QuantumCircuit, site: int, active_height_qubits: list[int], up_angles: ndarray[float],
                               down_angles: ndarray[float]):
        """Applies prefix-aware branch multiplexors with a parallel-friendly down sandwich.
        :param circuit: Circuit receiving the rotations.
        :param site: Index of the site being prepared.
        :param active_height_qubits: Counter qubits that can be active before the site.
        :param up_angles: Up-step angles indexed by each reachable height.
        :param down_angles: Conditional down-step angles indexed by each reachable height."""
        apply_prefix_uniformly_controlled_ry(circuit, up_angles, active_height_qubits, 3 * site)
        if down_angles.size <= 1:
            return
        half_down_angles = down_angles / 2
        apply_prefix_uniformly_controlled_ry(circuit, half_down_angles, active_height_qubits, 3 * site + 1)
        circuit.cx(3 * site, 3 * site + 1)
        apply_prefix_uniformly_controlled_ry(circuit, half_down_angles, active_height_qubits, 3 * site + 1)
        circuit.cx(3 * site, 3 * site + 1)

    def apply_controlled_increment(self, circuit: QuantumCircuit, control: int, register_qubits: list[int], borrowed_ancillas: list[int]):
        """Applies a depth-optimized controlled increment with a clean carry chain.
        :param circuit: Circuit receiving the controlled increment.
        :param control: Qubit enabling the increment.
        :param register_qubits: Register qubits in little-endian order.
        :param borrowed_ancillas: Clean temporary qubits used for the carry chain."""
        if not register_qubits:
            return
        if len(register_qubits) == 1:
            circuit.cx(control, register_qubits[0])
            return
        carries = borrowed_ancillas[:len(register_qubits) - 1]
        rccx = RCCXGate()
        rccx_inverse = rccx.inverse()
        circuit.append(rccx, [control, register_qubits[0], carries[0]])
        for index in range(1, len(register_qubits) - 1):
            circuit.append(rccx, [carries[index - 1], register_qubits[index], carries[index]])
        for index in range(len(register_qubits) - 1, 0, -1):
            circuit.cx(carries[index - 1], register_qubits[index])
            circuit.append(rccx_inverse, [carries[index - 2] if index >= 2 else control, register_qubits[index - 1], carries[index - 1]])
        circuit.cx(control, register_qubits[0])

    def update_stack(self, circuit: QuantumCircuit, num_sites: int, max_height: int, site: int):
        """Applies merged reversal layers for both possible stack directions.
        :param circuit: Circuit receiving the stack update.
        :param num_sites: Number of spin-2 sites in the Motzkin chain.
        :param max_height: Maximum reachable bracket height.
        :param site: Index of the site being prepared."""
        num_state_qubits = 3 * num_sites
        current_max_height = min(site, num_sites - site, max_height)
        max_height_before_up = min(site, num_sites - site - 2, max_height)
        can_pop = current_max_height >= 1
        top_stack_slot = max(max_height_before_up, current_max_height - 1 if can_pop else 0)
        stack_slots = [num_state_qubits - 1 - stack_index for stack_index in range(top_stack_slot + 1)]
        stack_reversal_pairs = [(stack_slots[index], stack_slots[top_stack_slot - index]) for index in range((top_stack_slot + 1) // 2)]
        stack_tail_reversal_pairs = [(stack_slots[1 + index], stack_slots[top_stack_slot - index]) for index in range(top_stack_slot // 2)]
        color_and_stack = [3 * site + 2] + stack_slots
        color_stack_reversal_pairs = [(color_and_stack[index], color_and_stack[top_stack_slot + 1 - index]) for index in range((top_stack_slot + 2) // 2)]

        if can_pop:
            circuit.cx(3 * site, 3 * site + 1)
            for slot_a, slot_b in stack_reversal_pairs:
                circuit.cswap(3 * site + 1, slot_a, slot_b)
            circuit.cx(3 * site, 3 * site + 1)
            for slot_a, slot_b in stack_tail_reversal_pairs:
                circuit.cswap(3 * site, slot_a, slot_b)
            for slot_a, slot_b in color_stack_reversal_pairs:
                circuit.cswap(3 * site + 1, slot_a, slot_b)
            circuit.ccx(3 * site, 3 * site + 2, num_state_qubits - 1)
            return
        for slot_a, slot_b in stack_reversal_pairs:
            circuit.cswap(3 * site, slot_a, slot_b)
        for slot_a, slot_b in stack_tail_reversal_pairs:
            circuit.cswap(3 * site, slot_a, slot_b)
        circuit.ccx(3 * site, 3 * site + 2, num_state_qubits - 1)


class ColoredFredkinPrep(TwoColorPrep):
    """Prepares exact colored Fredkin states through the common walk template."""

    def prepare(self, num_sites: int) -> QuantumCircuit:
        """Builds an exact Fredkin state-preparation circuit.
        :param num_sites: Even number of sites in the Fredkin chain.
        :return: Quantum circuit preparing the 2-colored Fredkin state."""
        assert num_sites >= 2 and num_sites % 2 == 0, "Fredkin words exist only for even num_sites"
        counts = self.build_completion_counts(num_sites)
        circuit = QuantumCircuit(2 * num_sites + max(1, (num_sites // 2).bit_length()))
        return super().prepare_template(circuit, counts)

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

    def prepare_directions(self, circuit: QuantumCircuit, counts: list[list[int]], site: int):
        """Prepares the Fredkin up-step amplitude from the binary height counter.
        :param circuit: Circuit receiving the direction preparation.
        :param counts: Completion-count table indexed by remaining sites and current height.
        :param site: Index of the site being prepared."""
        num_sites = len(counts) - 1
        max_height = len(counts[0]) - 2
        current_max_height = min(site, num_sites - site, max_height)
        num_state_qubits = 2 * num_sites
        height_qubits = list(range(num_state_qubits, num_state_qubits + max(1, max_height.bit_length())))
        active_height_qubits = height_qubits[:current_max_height.bit_length()]
        up_angles = np.zeros(2 ** len(active_height_qubits))
        care = np.zeros(2 ** len(active_height_qubits), dtype=bool)
        sites_left = num_sites - site
        for height in range(site % 2, current_max_height + 1, 2):
            care[height] = True
            probability = 2 * counts[sites_left - 1][height + 1] / counts[sites_left][height]
            up_angles[height] = 2 * np.arcsin(np.sqrt(min(1, probability)))
        apply_uniformly_controlled_ry(circuit, up_angles, active_height_qubits, 2 * site, care=care)

    def prepare_color(self, circuit: QuantumCircuit, site: int):
        """Prepares the binary color qubit for a Fredkin up step.
        :param circuit: Circuit receiving the color preparation.
        :param site: Index of the Fredkin site being prepared."""
        circuit.ch(2 * site, 2 * site + 1)

    def update_registers(self, circuit: QuantumCircuit, num_sites: int, max_height: int, site: int):
        """Updates the Fredkin height counter and packed color stack.
        :param circuit: Circuit receiving the register update.
        :param num_sites: Number of sites in the Fredkin chain.
        :param max_height: Maximum reachable walk height.
        :param site: Index of the site being prepared."""
        current_max_height = min(site, num_sites - site, max_height)
        num_state_qubits = 2 * num_sites
        height_qubits = list(range(num_state_qubits, num_state_qubits + max(1, max_height.bit_length())))
        stack_span = min(max_height, site + 1, num_sites - site)
        clean_tail = list(range(2 * (site + 1), num_state_qubits - stack_span))
        outgoing_height_qubits = height_qubits[:min(site + 1, num_sites - site - 1).bit_length()]
        controlled_counter_step(circuit, 2 * site, outgoing_height_qubits, clean_tail)
        max_prepush_stack_length = min(site, num_sites - site - 2)
        stack_qubits = [num_state_qubits - 1 - stack_index for stack_index in range(max(current_max_height, max_prepush_stack_length + 1))]
        self.push_color_stack(circuit, 2 * site, 2 * site + 1, stack_qubits[:max_prepush_stack_length + 1])
        if current_max_height >= 1:
            circuit.x(2 * site)
            controlled_counter_step(circuit, 2 * site, height_qubits[:current_max_height.bit_length()], clean_tail, -1)
            self.pop_color_stack(circuit, 2 * site, 2 * site + 1, stack_qubits[:current_max_height])
            circuit.x(2 * site)

    def finalize_registers(self, circuit: QuantumCircuit, num_sites: int):
        """Clears the deterministic final height-counter bit.
        :param circuit: Circuit receiving the final operation.
        :param num_sites: Number of sites in the Fredkin chain."""
        circuit.x(2 * num_sites)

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
