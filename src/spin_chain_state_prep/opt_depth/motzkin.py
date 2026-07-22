"""Prepares the spin-2 (2-colored) Motzkin state on 3 * num_sites data qubits
with an O(log num_sites)-qubit height counter, optimized for circuit depth.
================================================================================

Same state, same 3-qubits-per-site data encoding, and the same
``ceil(log2(num_sites/2 + 1))``-bit binary height counter as the CX-optimized
builder in opt_cx/motzkin.py, but with structural changes that cut the CX
count by ~25% and the CX depth by ~60% against the baseline it was measured on
(qiskit O3, basis cx/rz/sx/x):

1. Merged push/pop shift with a shared half-layer. Both shift directions are
   built from involution factorizations of the cyclic rotation, sharing their
   first factor. With color-stack slots x0..xT and A = [c_i, x0..xT]:

       push = rot(+1) on x[0..T]       = s3 o s2'
       pop  = rot(-1) on [c_i]+x[0..T] = s1 o s2'

   where s2' reverses x[0..T], s3 reverses x[1..T], and s1 reverses A -- each
   a single layer of disjoint swaps. Since the up and down flags are mutually
   exclusive, the sequence [s2' ctrl (u xor d)] [s3 ctrl u] [s1 ctrl d]
   [ccx(u, c_i, x0)] realizes both directions with ~1.5T cswaps instead of the
   ~2T of separate chains, and the pop's read+clear Toffoli pair disappears:
   c_i is element 0 of the rotated array (c_i = |0> on the down branch, so
   rot(-1) moves the popped color straight into c_i).

2. Sentinel-free stack. The height already lives in the binary counter, so
   the packed stack keeps colors only: windows shrink by one slot and the
   final-site fixup becomes two CNOTs.

3. One conjugated carry-chain incrementer per site. Decrement is the
   X-conjugated increment, so with scratch e = u xor d (held on the d-wire
   itself inside CX(u, d) conversion windows), CX(d -> bits); increment ctrl
   e; CX(d -> bits) does +1 on the up branch, -1 on the down branch, and
   nothing on flat -- one adder instead of two. The adder is the carry-chain
   construction, 2(w-1) Toffolis + w CNOTs, with w-1 clean ancillas borrowed
   from the idle |0> data qubits between the current site and the stack
   window (with an MCX-ladder fallback when the pool is short, near the end).

4. Pipeline-friendly ordering. Within a site the counter update is issued
   before the stack layers (disjoint wires, they commute). The next site's
   multiplexed rotations touch only the counter and its own three data
   qubits, so in the circuit DAG they execute concurrently with this site's
   swap layers, hiding the rotation cost under the shift cost.

5. Don't-care-aware multiplexed rotations. At each site the counter provably
   never exceeds the current maximum height, so all angle slots above it are
   free parameters. apply_prefix_uniformly_controlled_ry exploits this:
   unused high controls drop out entirely, and a recursive min(generic,
   split) synthesis brings the cost from 2^ceil(log2 r) toward r for r valid
   angles. The down rotation is a half-angle sandwich UCRy(b/2) CX(u, d)
   UCRy(b/2) CX(u, d) whose two identical inner multiplexors both get the
   treatment and whose don't-care tails cancel exactly on the u = 1 branch.
   Rotations stay exact; only unreachable branches carry synthesis-chosen
   angles.

6. Relative-phase Toffolis in all compute/uncompute pairs. Every Toffoli in
   the carry chain and in the MCX AND-ladder is paired with its inverse on
   identical control values, so Margolus RCCX gates (3 CX) replace full
   Toffolis (6 CX) with all relative phases cancelling exactly. The only
   full Toffolis left are the per-site color write ccx(u, c_i, x0) and the
   target flip of the rare MCX fallback. Both gadgets are verified
   exhaustively in the test suite, amplitudes compared including phase, for
   every counter width and MCX size any chain length produces.

Measured against the pre-merge baseline (qiskit 2.5, optimization_level=3):

    num_sites |  base CX  base depth |  this CX  this depth
            8 |      558        1133 |       434         500
           12 |     1232        2459 |       928        1039
           16 |     2086        4206 |      1546        1694
           20 |     3270        6636 |      2312        2524

Asymptotics: CX and depth remain Theta(num_sites^2) -- any exact site-by-site
scheme needs Theta(num_sites^2) distinct conditional angles -- with ~0.71x
and ~0.38x the baseline constants. A depth-Theta(N log N) variant exists
(one-hot height register with fanned-out controls) but costs ~2x the CX.

Qubit budget: 3 * num_sites data qubits + num_height_qubits = ceil(log2(num_sites/2+1)) ancillas
(scratch is borrowed from idle |0> data qubits and returned clean).

Requires: qiskit (tested with 2.5), numpy."""

import numpy as np
from numpy import ndarray
from qiskit import QuantumCircuit
from qiskit.circuit.library import RCCXGate

RCCX = RCCXGate()  # Margolus relative-phase Toffoli, 3 CX
RCCX_INVERSE = RCCXGate().inverse()


def build_completion_counts(num_sites: int) -> list[list[int]]:
    """Builds counts[sites_left][h] for 2-colored Motzkin completions from height h.
    :param num_sites: Number of spin-2 sites in the Motzkin chain.
    :return: Completion-count table indexed by remaining sites and current height."""
    counts = [[0] * (num_sites + 2) for _ in range(num_sites + 1)]
    counts[0][0] = 1
    for sites_left in range(1, num_sites + 1):
        for h in range(num_sites + 1):
            counts[sites_left][h] = counts[sites_left - 1][h] + 2 * counts[sites_left - 1][h + 1] + (counts[sites_left - 1][h - 1] if h > 0 else 0)
    return counts


def apply_uniformly_controlled_ry(qc: QuantumCircuit, angles: ndarray[float], controls: list[int], target: int, eps: float = 1e-12):
    """Applies Ry(angles[j]) to target when controls encode j in little-endian order.
    Recursive halving decomposition that prunes branches with degenerate angle tables.
    :param qc: Circuit receiving the multiplexed rotation.
    :param angles: Rotation angles indexed by control-register value.
    :param controls: Control qubits with controls[0] as the least-significant bit.
    :param target: Target qubit receiving each Ry rotation.
    :param eps: Absolute threshold below which rotations and angle differences are pruned."""
    angles = np.asarray(angles, dtype=float)
    if angles.size == 0 or np.max(np.abs(angles)) < eps:
        return
    if len(controls) == 0:
        qc.ry(float(angles[0]), target)
        return
    half = angles.size // 2
    mean = (angles[:half] + angles[half:]) / 2
    delta = (angles[:half] - angles[half:]) / 2
    if np.max(np.abs(delta)) < eps:
        apply_uniformly_controlled_ry(qc, mean, controls[:-1], target, eps)
        return
    apply_uniformly_controlled_ry(qc, mean, controls[:-1], target, eps)
    qc.cx(controls[-1], target)
    apply_uniformly_controlled_ry(qc, delta, controls[:-1], target, eps)
    qc.cx(controls[-1], target)


def prefix_multiplexor_cx_cost(num_valid_angles: int) -> int:
    """Predicts the CX cost of apply_prefix_uniformly_controlled_ry on a valid prefix of the given length.
    :param num_valid_angles: Number of reachable control-register values.
    :return: Predicted CX count of the don't-care synthesis."""
    if num_valid_angles <= 1:
        return 0
    num_controls = (num_valid_angles - 1).bit_length()  # ceil(log2 num_valid_angles)
    if num_valid_angles == (1 << num_controls):
        return 1 << num_controls
    half = 1 << (num_controls - 1)
    return min(1 << num_controls, half + 2 + prefix_multiplexor_cx_cost(num_valid_angles - half))


def apply_prefix_uniformly_controlled_ry(qc: QuantumCircuit | None, angles: ndarray[float], controls: list[int], target: int,
                                         eps: float = 1e-12) -> ndarray[float]:
    """Applies a multiplexed Ry with a don't-care promise: the control register never
    holds a value >= len(angles) in the state this is applied to. Slots beyond the
    given prefix are free parameters, which the synthesis exploits to beat the generic
    2^k multiplexor cost (~len(angles) instead of 2^ceil(log2 len(angles)) when favorable).
    :param qc: Circuit receiving the multiplexed rotation, or None for a dry run emitting no gates.
    :param angles: Rotation angles for the reachable control-register values (the valid prefix).
    :param controls: Control qubits with controls[0] as the least-significant bit.
    :param target: Target qubit receiving each Ry rotation.
    :param eps: Absolute threshold below which rotations and angle differences are pruned.
    :return: Effective angle vector of length 2^len(controls) actually implemented --
        exact on the valid prefix, synthesis-chosen on the don't-care tail."""
    num_controls = len(controls)
    full_size = 1 << num_controls
    angles = np.asarray(angles, dtype=float)
    prefix_size = angles.size
    if prefix_size == 0 or np.max(np.abs(angles)) < eps:
        return np.zeros(full_size)
    if num_controls == 0:
        if qc is not None:
            qc.ry(float(angles[0]), target)
        return np.array([float(angles[0])])
    half = 1 << (num_controls - 1)
    if prefix_size <= half:
        # the most-significant control is never 1 on reachable values: drop it entirely
        effective = apply_prefix_uniformly_controlled_ry(qc, angles, controls[:-1], target, eps)
        return np.concatenate([effective, effective])
    low, high = angles[:half].copy(), angles[half:]
    delta_prefix = (low[:prefix_size - half] - high) / 2
    if delta_prefix.size == 0 or np.max(np.abs(delta_prefix)) < eps:
        # high prefix equals low prefix: the most-significant control is irrelevant on valid slots
        effective = apply_prefix_uniformly_controlled_ry(qc, low, controls[:-1], target, eps)
        return np.concatenate([effective, effective])
    if full_size <= half + 2 + prefix_multiplexor_cx_cost(prefix_size - half):
        # a generic multiplexor over exactly ceil(log2 prefix_size) bits is cheaper
        padded = np.zeros(full_size)
        padded[:prefix_size] = angles
        if qc is not None:
            apply_uniformly_controlled_ry(qc, padded, controls, target, eps)
        return padded
    # split: UCRy(mean) . CX . UCRy(delta) . CX with delta itself a fresh don't-care
    # problem; the mean multiplexor absorbs whatever angles the delta synthesis chose
    # on the don't-care tail (dry run to find out)
    effective_delta = apply_prefix_uniformly_controlled_ry(None, delta_prefix, controls[:-1], target, eps)
    mean = low - effective_delta
    if qc is not None:
        apply_uniformly_controlled_ry(qc, mean, controls[:-1], target, eps)
        qc.cx(controls[-1], target)
        apply_prefix_uniformly_controlled_ry(qc, delta_prefix, controls[:-1], target, eps)
        qc.cx(controls[-1], target)
    return np.concatenate([mean + effective_delta, mean - effective_delta])


def apply_mcx_with_borrowed_ancillas(qc: QuantumCircuit, controls: list[int], target: int, borrowed_ancillas: list[int]):
    """Applies a multi-controlled X via the clean-ancilla AND-ladder: 2k-3 Toffolis for k controls.
    Every ladder gate is paired with its inverse on identical control values, so Margolus
    relative-phase Toffolis (3 CX) replace full Toffolis with all phases cancelling exactly;
    only the target flip needs a full Toffoli. Falls back to qiskit's built-in mcx when
    the ancilla pool is too small.
    :param qc: Circuit receiving the gate sequence.
    :param controls: Control qubits.
    :param target: Target qubit.
    :param borrowed_ancillas: Clean |0> qubits available for the ladder (returned clean)."""
    num_controls = len(controls)
    if num_controls == 0:
        qc.x(target)
        return
    if num_controls == 1:
        qc.cx(controls[0], target)
        return
    if num_controls == 2:
        qc.ccx(controls[0], controls[1], target)
        return
    num_needed = num_controls - 2
    if len(borrowed_ancillas) < num_needed:
        qc.mcx(list(controls), target)
        return
    ladder = borrowed_ancillas[:num_needed]
    qc.append(RCCX, [controls[0], controls[1], ladder[0]])
    for j in range(num_needed - 1):
        qc.append(RCCX, [ladder[j], controls[j + 2], ladder[j + 1]])
    qc.ccx(ladder[-1], controls[-1], target)
    for j in range(num_needed - 2, -1, -1):
        qc.append(RCCX_INVERSE, [ladder[j], controls[j + 2], ladder[j + 1]])
    qc.append(RCCX_INVERSE, [controls[0], controls[1], ladder[0]])


def apply_controlled_increment(qc: QuantumCircuit, control: int, register_bits: list[int], borrowed_ancillas: list[int]):
    """Applies +1 (mod 2^len(register_bits)) to a little-endian register when control = 1.
    Uses the carry-chain construction, 2(w-1) Toffolis + w CNOTs with w-1 clean ancillas;
    each carry is uncomputed by the inverse Margolus gate before its own controls are
    modified, so all relative phases cancel exactly. Falls back to an MSB-first MCX
    ripple when the ancilla pool is too small.
    :param qc: Circuit receiving the gate sequence.
    :param control: Control qubit enabling the increment.
    :param register_bits: Register qubits in little-endian order.
    :param borrowed_ancillas: Clean |0> qubits available for the carry chain (returned clean)."""
    width = len(register_bits)
    if width == 0:
        return
    if width == 1:
        qc.cx(control, register_bits[0])
        return
    if len(borrowed_ancillas) >= width - 1:
        carries = borrowed_ancillas[:width - 1]
        qc.append(RCCX, [control, register_bits[0], carries[0]])
        for j in range(1, width - 1):
            qc.append(RCCX, [carries[j - 1], register_bits[j], carries[j]])
        for j in range(width - 1, 0, -1):
            qc.cx(carries[j - 1], register_bits[j])
            qc.append(RCCX_INVERSE, [carries[j - 2] if j >= 2 else control, register_bits[j - 1], carries[j - 1]])
        qc.cx(control, register_bits[0])
    else:
        for j in range(width - 1, -1, -1):
            apply_mcx_with_borrowed_ancillas(qc, [control] + register_bits[:j], register_bits[j], borrowed_ancillas)


def colored_motzkin_circuit(num_sites: int) -> QuantumCircuit:
    """Builds a depth-optimized state-preparation circuit for the 2-colored Motzkin state on
    3 * num_sites data qubits + num_height_qubits = ceil(log2(num_sites/2+1)) height-counter ancillas.

    The packed color stack in the idle data tail holds colors only (the height lives in
    the binary counter); push and pop share a reversal half-layer, the counter update is
    one conjugated carry-chain incrementer, and the rotations use don't-care multiplexor
    synthesis (see module docstring).
    :param num_sites: Number of spin-2 sites in the Motzkin chain.
    :return: Quantum circuit preparing the 2-colored Motzkin state."""
    assert num_sites >= 1
    counts = build_completion_counts(num_sites)
    max_h = num_sites // 2
    num_height_qubits = max(1, max_h.bit_length())  # ceil(log2(max_h+1)) counter bits
    num_state_qubits = 3 * num_sites
    qc = QuantumCircuit(num_state_qubits + num_height_qubits, name=f"motzkin_s2_depth_num_sites{num_sites}")

    u = lambda i: 3 * i  # up flag of site i
    d = lambda i: 3 * i + 1  # down flag
    c = lambda i: 3 * i + 2  # color bit
    stack = lambda k: num_state_qubits - 1 - k  # packed color-stack slot k (k=0 top), idle tail; no sentinel
    height_bits = [num_state_qubits + k for k in range(num_height_qubits)]  # height counter (LSB first)

    for i in range(num_sites - 1):  # site num_sites - 1 handled separately below
        sites_left = num_sites - i  # remaining sites, including site i
        current_max_h = min(max_h, i, sites_left)  # max possible height before site i
        active_height_bits = height_bits[:current_max_h.bit_length()]

        # (1) up-amplitude rotation on u_i, multiplexed over active counter bits;
        # counter values above current_max_h are unreachable -> don't-care synthesis
        angles_up = [0.0] * (current_max_h + 1)
        for h in range(current_max_h + 1):
            if counts[sites_left][h] == 0:
                continue
            p = 2 * counts[sites_left - 1][h + 1] / counts[sites_left][h]  # P(up | height h)
            angles_up[h] = 2 * np.arcsin(np.sqrt(min(1.0, p)))
        apply_prefix_uniformly_controlled_ry(qc, angles_up, active_height_bits, u(i))

        # (2) down-vs-flat rotation on d_i as a half-angle sandwich that fires only on
        # the u_i = 0 branch; the two inner multiplexors are identical calls, so both
        # enjoy the don't-care synthesis and their don't-care tails cancel
        if current_max_h >= 1:
            half_angles_down = [0.0] * (current_max_h + 1)
            for h in range(1, current_max_h + 1):
                total = counts[sites_left - 1][h] + counts[sites_left - 1][h - 1]
                if total == 0:
                    continue
                p = counts[sites_left - 1][h - 1] / total  # P(down | not up)
                half_angles_down[h] = np.arcsin(np.sqrt(min(1.0, p)))  # half angle
            apply_prefix_uniformly_controlled_ry(qc, half_angles_down, active_height_bits, d(i))
            qc.cx(u(i), d(i))
            apply_prefix_uniformly_controlled_ry(qc, half_angles_down, active_height_bits, d(i))
            qc.cx(u(i), d(i))

        # (3) fresh uniform color for an up step
        qc.ch(u(i), c(i))

        # ---- window sizes for the merged push/pop
        max_height_before_up = min(i, num_sites - i - 2, max_h)  # heights that still allow an up step
        can_pop = current_max_h >= 1  # no down step at site 0
        top_stack_slot = max(max_height_before_up, (current_max_h - 1) if can_pop else 0)
        stack_slots = [stack(k) for k in range(top_stack_slot + 1)]

        # idle |0> data qubits between this site and the stack window,
        # borrowed for the incrementer's carry chain and returned clean
        borrowed_ancillas = list(range(3 * (i + 1), num_state_qubits - (top_stack_slot + 1)))

        # reversal layers: push = s3 o s2' on x, pop = s1 o s2' on [c_i]+x
        stack_reversal_pairs = [(stack_slots[j], stack_slots[top_stack_slot - j]) for j in range((top_stack_slot + 1) // 2)]
        stack_tail_reversal_pairs = [(stack_slots[1 + j], stack_slots[top_stack_slot - j]) for j in range(top_stack_slot // 2)]
        color_and_stack = [c(i)] + stack_slots
        color_stack_reversal_pairs = [(color_and_stack[j], color_and_stack[top_stack_slot + 1 - j]) for j in range((top_stack_slot + 2) // 2)]

        if can_pop:
            # (4) counter += 1 (up) / -= 1 (down) FIRST: releases the counter early so the
            # next site's rotations pipeline under this site's stack layers. The
            # u-xor-d control lives on the d-wire itself inside CX(u, d) conversion
            # windows -- no extra scratch qubit, same CX count.
            updated_height_bits = height_bits[:max(min(max_h, i + 1, num_sites - i - 1).bit_length(), len(active_height_bits))]
            for bit in updated_height_bits:
                qc.cx(d(i), bit)  # X-conjugation of the register on the down branch
            qc.cx(u(i), d(i))  # d-wire now holds u xor d
            apply_controlled_increment(qc, d(i), updated_height_bits, borrowed_ancillas)
            qc.cx(u(i), d(i))  # restore d
            for bit in updated_height_bits:
                qc.cx(d(i), bit)

            # (5) merged stack shift (second u-xor-d window for the shared layer s2')
            qc.cx(u(i), d(i))
            for slot_a, slot_b in stack_reversal_pairs:
                qc.cswap(d(i), slot_a, slot_b)
            qc.cx(u(i), d(i))
            for slot_a, slot_b in stack_tail_reversal_pairs:
                qc.cswap(u(i), slot_a, slot_b)
            for slot_a, slot_b in color_stack_reversal_pairs:
                qc.cswap(d(i), slot_a, slot_b)
            qc.ccx(u(i), c(i), stack(0))  # push: write the color to the top slot
        else:
            updated_height_bits = height_bits[:min(max_h, i + 1, num_sites - i - 1).bit_length()]
            apply_controlled_increment(qc, u(i), updated_height_bits, borrowed_ancillas)
            for slot_a, slot_b in stack_reversal_pairs:
                qc.cswap(u(i), slot_a, slot_b)
            for slot_a, slot_b in stack_tail_reversal_pairs:
                qc.cswap(u(i), slot_a, slot_b)
            qc.ccx(u(i), c(i), stack(0))

    # site num_sites - 1: height in {0, 1}; the surviving color (if any) already sits on
    # stack slot 0 == c(num_sites - 1). Set the down flag from the counter bit and clear it.
    qc.cx(height_bits[0], d(num_sites - 1))
    qc.cx(d(num_sites - 1), height_bits[0])
    return qc
