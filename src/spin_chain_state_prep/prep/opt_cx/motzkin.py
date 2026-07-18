"""
Prepares the spin-2 (2-colored) Motzkin state on 3 * num_sites data qubits
with an O(log num_sites)-qubit height counter.
================================================================================

Builds a site-by-site state-preparation circuit for the standard
3-qubits-per-site encoding.  A dynamic-programming table stores the number of
valid colored Motzkin completions for each remaining length and current height.
Those counts set the local up, down, and flat branch probabilities.

State layout
------------
The circuit stores bracket colors in a packed shift-register stack located in
the idle data tail.  Bits 0..h-1 contain the colors of currently open brackets,
with bit 0 as the top.  The current height h is stored separately in a binary
counter with ``ceil(log2(num_sites/2 + 1))`` ancilla qubits.

At each site, uniformly-controlled R_y rotations read the height counter and
prepare the next-step distribution from the completion counts.  An up step
chooses a fresh color, pushes it onto the color stack, and increments the
height counter.  A down step pops the top color into the site and decrements
the counter.  The final site copies the remaining height bit into the down flag
and returns the counter to |0>, so the output state lives entirely on the data
register.

Correctness invariant: on every basis path the counter equals the bracket
height, and every relative-phase gate is exact on the reachable support.  The
counter is returned to |0> at the final site, so it factorizes out and the data
qubits hold the pure Motzkin state.

Qubit budget: 3 * num_sites data qubits + num_height_qubits = ceil(log2(num_sites/2+1)) ancillas.

Requires: qiskit (tested with 2.4), numpy.
"""

import numpy as np
from qiskit import QuantumCircuit

from spin_chain_state_prep.prep.common import apply_uniformly_controlled_ry, pop_color_stack, prepare_walk_state_info, push_color_stack, report_case


def build_completion_counts(num_sites):
    """counts[sites_left][h] = # of 2-colored Motzkin completions of length sites_left from height h."""
    counts = [[0] * (num_sites + 2) for _ in range(num_sites + 1)]
    counts[0][0] = 1
    for sites_left in range(1, num_sites + 1):
        for h in range(num_sites + 1):
            counts[sites_left][h] = counts[sites_left-1][h] + 2 * counts[sites_left-1][h+1] + (counts[sites_left-1][h-1] if h > 0 else 0)
    return counts


def colored_motzkin_circuit_ancilla(num_sites):
    """State-prep circuit for the s=2 colored Motzkin state, num_sites sites, on
    3 * num_sites data qubits + num_height_qubits = ceil(log2(num_sites/2+1)) height-counter ancillas.

    The color stack lives in the idle data tail: bits 0..h-1 hold the
    open-bracket colors (bit 0 = top of stack) and the height h itself lives
    only in the binary counter, so the branch rotations multiplex over
    O(log num_sites) qubits."""
    def clean_tail(i):
        """Returns data qubits guaranteed |0> on the support while site i is processed.
        :param i: Site index being processed.
        :return: Borrowable data-qubit indices above the written sites and below every possibly occupied stack color bit."""
        stack_span = min(max_h, i + 1, num_sites - i)
        return list(range(3 * (i + 1), num_state_qubits - stack_span))

    assert num_sites >= 1
    counts = build_completion_counts(num_sites)
    max_h = num_sites // 2
    num_height_qubits = max(1, max_h.bit_length())  # ceil(log2(max_h+1)) counter bits
    num_state_qubits = 3 * num_sites
    num_total_qubits = num_state_qubits + num_height_qubits
    qc = QuantumCircuit(num_total_qubits, name=f"motzkin_s2_anc_num_sites{num_sites}")

    u = lambda i: 3 * i  # up flag of site i
    d = lambda i: 3 * i + 1  # down flag
    c = lambda i: 3 * i + 2  # color bit
    stack = lambda k: num_state_qubits - 1 - k  # color-stack bit k (k=0 top), idle tail
    height = range(num_state_qubits, num_state_qubits + num_height_qubits)  # height counter bits (LSB first)

    # stack starts empty; counter starts at height 0
    for i in range(num_sites - 1):  # site num_sites - 1 handled separately below
        sites_left = num_sites - i  # remaining sites, including site i
        current_max_h = min(i, sites_left)  # max possible height before site i
        active_height_bits = list(height[:current_max_h.bit_length()])

        # (1) up-amplitude rotation on u_i, multiplexed over active height bits;
        #     counter values above current_max_h are unreachable -> free (unused)
        angles_up = np.zeros(2 ** len(active_height_bits))
        care_up = np.zeros(2 ** len(active_height_bits), dtype=bool)
        care_up[:current_max_h + 1] = True
        for h in range(current_max_h + 1):
            p = 2 * counts[sites_left-1][h+1] / counts[sites_left][h]  # P(up | height h)
            angles_up[h] = 2 * np.arcsin(np.sqrt(min(1, p)))
        apply_uniformly_controlled_ry(qc, angles_up, active_height_bits, u(i), care=care_up)

        # (2) down-vs-flat rotation on d_i, multiplexed over active height bits
        #     and u_i (most-significant control); angle 0 whenever u_i = 1 or h = 0
        angles_down = np.zeros(2 ** (len(active_height_bits) + 1))
        care_down = np.zeros(2 ** (len(active_height_bits) + 1), dtype=bool)
        care_down[:current_max_h + 1] = True
        care_down[2 ** len(active_height_bits):2 ** len(active_height_bits) + current_max_h + 1] = True
        for h in range(current_max_h + 1):
            if h >= 1:
                p = counts[sites_left-1][h-1] / (counts[sites_left-1][h] + counts[sites_left-1][h-1])  # P(down | not up)
                angles_down[h] = 2 * np.arcsin(np.sqrt(min(1, p)))
        apply_uniformly_controlled_ry(qc, angles_down, active_height_bits + [u(i)], d(i), care=care_down)

        # (3) fresh uniform color for an up step
        qc.ch(u(i), c(i))

        # (4) push, controlled on u_i:  shift colors up, copy c_i on top, counter += 1
        max_prepush_stack_len = min(i, num_sites - i - 2)
        outgoing_height_bits = list(height[:min(i + 1, num_sites - i - 1).bit_length()])
        push_color_stack(qc, u(i), c(i), [stack(k) for k in range(max_prepush_stack_len + 1)], outgoing_height_bits, clean_tail(i))

        # (5) pop, controlled on d_i:  c_i <- top color, shift colors down, counter -= 1
        if current_max_h >= 1:  # no down step at site 0
            pop_color_stack(qc, d(i), c(i), [stack(k) for k in range(current_max_h)], active_height_bits, clean_tail(i))

    # site num_sites - 1: height in {0,1}; the top color already sits on c(num_sites - 1) (= stack
    # bit 0) and d(num_sites - 1) (= stack bit 1) is |0>, so the site only needs its
    # down flag copied out of the counter, which also cleans the counter.
    qc.cx(height[0], d(num_sites - 1))
    qc.cx(d(num_sites - 1), height[0])
    return qc


def target_indices(num_sites):
    """Little-endian basis indices of all 2-colored Motzkin words of length num_sites
    in the chosen encoding (qubit q contributes 2^q).  Ancilla qubits sit at
    higher indices and are 0, so these indices are also the full-register
    indices of the prepared state."""
    idxs = []
    def rec(pos, stack, idx):
        if pos == num_sites:
            if not stack:
                idxs.append(idx)
            return
        if len(stack) > num_sites - pos:
            return
        b = 3 * pos
        rec(pos + 1, stack, idx)  # flat
        for col in (0, 1):  # up_col
            stack.append(col)
            rec(pos + 1, stack, idx | (1 << b) | (col << (b + 2)))
            stack.pop()
        if stack:  # down
            col = stack.pop()
            rec(pos + 1, stack, idx | (1 << (b + 1)) | (col << (b + 2)))
            stack.append(col)
    rec(0, [], 0)
    return idxs


def prepare_motzkin_state_info(num_sites: int, verify: bool) -> dict:
    """Prepares, transpiles, and optionally verifies an ancilla Motzkin circuit.
    :param num_sites: Number of spin-2 sites in the Motzkin chain.
    :param verify: Whether to compare the transpiled circuit statevector with the exact target state.
    :return: Dictionary containing circuit size, Motzkin count, transpiled CX count and depth, and verification data if requested."""
    qc = colored_motzkin_circuit_ancilla(num_sites)
    num_words = build_completion_counts(num_sites)[num_sites][0]
    return prepare_walk_state_info(qc, num_sites, 3 * num_sites, num_words, target_indices(num_sites) if verify else None)


def run_case(num_sites: int, verify: bool) -> dict:
    """Runs a Motzkin preparation case and prints the historical report format.
    :param num_sites: Number of spin-2 sites in the Motzkin chain.
    :param verify: Whether to compare the transpiled circuit statevector with the exact target state.
    :return: Dictionary containing circuit size, Motzkin count, transpiled CX count and depth, and verification data if requested."""
    info = prepare_motzkin_state_info(num_sites, verify)
    report_case(info, "Motzkin", 3)
    return info


if __name__ == "__main__":
    # --- exact statevector verification (cheap, only run for num_sites <= 6) ---------
    print("== exact statevector verification (data qubits + ancilla=0) ==")
    run_case(2, verify=True)
    run_case(4, verify=True)
    run_case(6, verify=True)

    # --- transpiled resource estimates only (NO statevector) for larger num_sites ----
    print("\n== transpiled resource estimates (no statevector) ==")
    for num_sites in (8, 10, 12, 14, 16, 18):
        run_case(num_sites, verify=False)
