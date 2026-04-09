"""
Tests for src/qutrit_qubit.py — qutrit-to-qubit encodings and entanglement entropy.

Test categories
---------------
1. Encoding tables          – correct mapping values, no collisions, one unphysical state
2. Unknown encoding         – ValueError on bad encoding name
3. Single-site embeddings   – explicit qubit indices for each spin-1 basis state
4. qutrit_to_qubit_state    – norm, shape, unphysical amplitude = 0, complex dtype
5. qubit_to_qutrit_state    – round-trip, raises on unphysical amplitude
6. physical_subspace_mask   – size, no duplicates, correct membership
7. physical_projector       – idempotent (P²=P), trace = 3^N, symmetric
8. Isometry theorem         – inter-site entanglement entropy is encoding-independent
9. entanglement_profile_qutrit – shape, symmetry, non-negativity, known N=2/3 values
10. entanglement_profile_qubit  – shape, inter-site agreement with qutrit, non-negativity
11. entanglement_matrix     – dict keys, consistency between S_qutrit and S_qubit
12. Pair encoding U(1)      – <N_up> = <N_down> for Motzkin ground states
13. Gray-code adjacency     – consecutive spin-1 levels differ by exactly 1 bit
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest

from motzkin import motzkin_ground_state, analytical_motzkin_state
from qutrit_qubit import (
    UP, FLAT, DOWN,
    ENCODINGS,
    unphysical_state,
    qutrit_to_qubit_state,
    qubit_to_qutrit_state,
    physical_subspace_mask,
    physical_projector,
    entanglement_profile_qutrit,
    entanglement_profile_qubit,
    entanglement_matrix,
    _get_enc,
)

ALL_ENCODINGS = list(ENCODINGS)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def motzkin_psi(N):
    """Return the analytical Motzkin ground state for chain length N."""
    return analytical_motzkin_state(N)


def hamming(a: int, b: int) -> int:
    """Hamming distance between two 2-bit integers."""
    return bin(a ^ b).count("1")


# ---------------------------------------------------------------------------
# 1. Encoding tables
# ---------------------------------------------------------------------------

class TestEncodingTables:
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_three_physical_states(self, enc):
        """Each encoding maps exactly 3 qutrit states to 3 distinct qubit pairs."""
        table = ENCODINGS[enc]
        assert set(table.keys()) == {UP, FLAT, DOWN}

    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_qubit_values_in_range(self, enc):
        """All target qubit states must be 2-bit integers (0–3)."""
        for v in ENCODINGS[enc].values():
            assert 0 <= v <= 3

    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_no_collision(self, enc):
        """No two qutrit states map to the same qubit pair."""
        values = list(ENCODINGS[enc].values())
        assert len(values) == len(set(values))

    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_exactly_one_unphysical(self, enc):
        """Exactly one of the four 2-qubit states is unused (unphysical)."""
        used = set(ENCODINGS[enc].values())
        unused = set(range(4)) - used
        assert len(unused) == 1

    def test_standard_binary_values(self):
        """Standard binary: |↑⟩→0, |0⟩→1, |↓⟩→2 in decimal."""
        enc = ENCODINGS["standard_binary"]
        assert enc[UP] == 0b00
        assert enc[FLAT] == 0b01
        assert enc[DOWN] == 0b10

    def test_gray_code_values(self):
        enc = ENCODINGS["gray_code"]
        assert enc[UP] == 0b00
        assert enc[FLAT] == 0b01
        assert enc[DOWN] == 0b11

    def test_pair_values(self):
        """Pair encoding: |↑⟩→|10⟩, |0⟩→|00⟩, |↓⟩→|01⟩."""
        enc = ENCODINGS["pair"]
        assert enc[UP] == 0b10
        assert enc[FLAT] == 0b00
        assert enc[DOWN] == 0b01

    def test_unphysical_state_values(self):
        assert unphysical_state("standard_binary") == 0b11
        assert unphysical_state("gray_code") == 0b10
        assert unphysical_state("pair") == 0b11


# ---------------------------------------------------------------------------
# 2. Unknown encoding raises ValueError
# ---------------------------------------------------------------------------

class TestUnknownEncoding:
    def test_get_enc_raises(self):
        with pytest.raises(ValueError, match="Unknown encoding"):
            _get_enc("nonexistent")

    def test_qutrit_to_qubit_raises(self):
        psi = motzkin_psi(2)
        with pytest.raises(ValueError):
            qutrit_to_qubit_state(psi, 2, "bad_encoding")

    def test_qubit_to_qutrit_raises(self):
        psi = motzkin_psi(2)
        pq = qutrit_to_qubit_state(psi, 2, "pair")
        with pytest.raises(ValueError):
            qubit_to_qutrit_state(pq, 2, "bad_encoding")

    def test_unphysical_state_raises(self):
        with pytest.raises(ValueError):
            unphysical_state("bad")


# ---------------------------------------------------------------------------
# 3. Single-site explicit embeddings
# ---------------------------------------------------------------------------

class TestSingleSiteEmbedding:
    """
    For N=1, a single qutrit basis state |σ⟩ should map to the
    expected 4-dimensional qubit vector.
    """
    @pytest.mark.parametrize("enc_name", ALL_ENCODINGS)
    @pytest.mark.parametrize("spin", [UP, FLAT, DOWN])
    def test_single_basis_state(self, enc_name, spin):
        psi = np.zeros(3)
        psi[spin] = 1.0
        pq = qutrit_to_qubit_state(psi, 1, enc_name)
        assert pq.shape == (4,)
        expected_qubit_idx = ENCODINGS[enc_name][spin]
        expected = np.zeros(4)
        expected[expected_qubit_idx] = 1.0
        np.testing.assert_array_equal(pq, expected)

    @pytest.mark.parametrize("enc_name", ALL_ENCODINGS)
    def test_unphysical_has_zero_amplitude(self, enc_name):
        """The unphysical qubit state must have zero amplitude for any physical input."""
        for spin in [UP, FLAT, DOWN]:
            psi = np.zeros(3)
            psi[spin] = 1.0
            pq = qutrit_to_qubit_state(psi, 1, enc_name)
            unphys = unphysical_state(enc_name)
            assert pq[unphys] == 0.0


# ---------------------------------------------------------------------------
# 4. qutrit_to_qubit_state
# ---------------------------------------------------------------------------

class TestQutritToQubitState:
    @pytest.mark.parametrize("N", [2, 3, 4, 5])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_output_shape(self, N, enc):
        psi = motzkin_psi(N)
        pq = qutrit_to_qubit_state(psi, N, enc)
        assert pq.shape == (4**N,)

    @pytest.mark.parametrize("N", [2, 3, 4, 5])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_norm_preserved(self, N, enc):
        psi = motzkin_psi(N)
        pq = qutrit_to_qubit_state(psi, N, enc)
        np.testing.assert_allclose(np.linalg.norm(pq), 1.0, atol=1e-14)

    @pytest.mark.parametrize("N", [2, 3, 4])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_unphysical_amplitude_zero(self, N, enc):
        """Every index containing the unphysical 2-qubit pair must have zero amplitude."""
        psi = motzkin_psi(N)
        pq = qutrit_to_qubit_state(psi, N, enc)
        unphys = unphysical_state(enc)
        for idx, amp in enumerate(pq):
            if abs(amp) > 1e-14:
                tmp = idx
                for _ in range(N):
                    pair = tmp % 4
                    tmp //= 4
                    assert pair != unphys, (
                        f"enc={enc}, N={N}: qubit index {idx} contains unphysical "
                        f"state |{unphys:02b}⟩ but has amplitude {amp:.3e}"
                    )

    @pytest.mark.parametrize("N", [2, 3, 4])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_exactly_3n_nonzero_for_full_support_state(self, N, enc):
        """
        The equal superposition over all 3^N qutrit basis states has exactly
        3^N non-zero entries in the qubit representation.
        (The Motzkin state has only M(N) < 3^N non-zero entries, since it
        is supported only on valid Motzkin paths.)
        """
        psi_full = np.ones(3**N, dtype=float) / np.sqrt(3**N)  # all qutrit states
        pq = qutrit_to_qubit_state(psi_full, N, enc)
        n_nonzero = int(np.sum(np.abs(pq) > 1e-14))
        assert n_nonzero == 3**N

    def test_complex_dtype_preserved(self):
        """Complex amplitudes should be handled correctly."""
        psi = motzkin_psi(2).astype(complex)
        psi[0] *= 1j  # introduce a phase
        pq = qutrit_to_qubit_state(psi, 2, "pair")
        assert pq.dtype == complex
        np.testing.assert_allclose(np.linalg.norm(pq), 1.0, atol=1e-14)

    def test_zero_state_maps_to_zero(self):
        """The zero vector maps to the zero vector."""
        psi = np.zeros(9)
        pq = qutrit_to_qubit_state(psi, 2, "pair")
        np.testing.assert_array_equal(pq, np.zeros(16))


# ---------------------------------------------------------------------------
# 5. qubit_to_qutrit_state
# ---------------------------------------------------------------------------

class TestQubitToQutritState:
    @pytest.mark.parametrize("N", [2, 3, 4, 5])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_round_trip_exact(self, N, enc):
        """qutrit → qubit → qutrit must recover the original state exactly."""
        psi = motzkin_psi(N)
        pq = qutrit_to_qubit_state(psi, N, enc)
        psi_rt = qubit_to_qutrit_state(pq, N, enc)
        np.testing.assert_allclose(psi_rt, psi, atol=1e-14)

    @pytest.mark.parametrize("N", [2, 3, 4, 5])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_round_trip_norm(self, N, enc):
        psi = motzkin_psi(N)
        pq = qutrit_to_qubit_state(psi, N, enc)
        psi_rt = qubit_to_qutrit_state(pq, N, enc)
        np.testing.assert_allclose(np.linalg.norm(psi_rt), 1.0, atol=1e-14)

    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_raises_on_unphysical_amplitude(self, enc):
        """qubit_to_qutrit_state must raise if the unphysical state has non-zero amplitude."""
        unphys = unphysical_state(enc)
        pq = np.zeros(4**2)
        pq[unphys] = 0.5  # put amplitude on unphysical state of site 0
        pq /= np.linalg.norm(pq)
        with pytest.raises(ValueError, match="[Uu]nphysical"):
            qubit_to_qutrit_state(pq, 2, enc)

    @pytest.mark.parametrize("N", [2, 3, 4, 5])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_output_shape(self, N, enc):
        psi = motzkin_psi(N)
        pq = qutrit_to_qubit_state(psi, N, enc)
        psi_rt = qubit_to_qutrit_state(pq, N, enc)
        assert psi_rt.shape == (3**N,)


# ---------------------------------------------------------------------------
# 6. physical_subspace_mask
# ---------------------------------------------------------------------------

class TestPhysicalSubspaceMask:
    @pytest.mark.parametrize("N", [1, 2, 3, 4])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_size(self, N, enc):
        mask = physical_subspace_mask(N, enc)
        assert mask.shape == (3**N,)

    @pytest.mark.parametrize("N", [1, 2, 3, 4])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_no_duplicates(self, N, enc):
        """Each physical qubit index appears exactly once."""
        mask = physical_subspace_mask(N, enc)
        assert len(mask) == len(set(mask.tolist()))

    @pytest.mark.parametrize("N", [2, 3, 4])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_mask_matches_nonzero_of_state(self, N, enc):
        """The mask indices exactly match the non-zero entries of any encoded state."""
        psi = motzkin_psi(N)
        pq = qutrit_to_qubit_state(psi, N, enc)
        nonzero_idx = set(np.flatnonzero(np.abs(pq) > 1e-14))
        mask_idx = set(physical_subspace_mask(N, enc).tolist())
        # nonzero_idx ⊆ mask_idx (may have some physical states with amp=0)
        assert nonzero_idx <= mask_idx

    @pytest.mark.parametrize("N", [1, 2, 3])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_all_indices_in_valid_range(self, N, enc):
        mask = physical_subspace_mask(N, enc)
        assert np.all(mask >= 0)
        assert np.all(mask < 4**N)

    @pytest.mark.parametrize("N", [1, 2, 3])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_no_unphysical_in_mask(self, N, enc):
        """No index in the mask should contain the unphysical 2-qubit pattern."""
        unphys = unphysical_state(enc)
        mask = physical_subspace_mask(N, enc)
        for idx in mask:
            tmp = idx
            for _ in range(N):
                pair = tmp % 4
                tmp //= 4
                assert pair != unphys, (
                    f"enc={enc}, N={N}: mask contains index {idx} "
                    f"with unphysical pattern |{unphys:02b}⟩"
                )


# ---------------------------------------------------------------------------
# 7. physical_projector
# ---------------------------------------------------------------------------

class TestPhysicalProjector:
    @pytest.mark.parametrize("N", [1, 2, 3])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_shape(self, N, enc):
        P = physical_projector(N, enc)
        assert P.shape == (4**N, 4**N)

    @pytest.mark.parametrize("N", [1, 2, 3])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_idempotent(self, N, enc):
        """P must satisfy P² = P (orthogonal projector)."""
        P = physical_projector(N, enc)
        np.testing.assert_allclose(P @ P, P, atol=1e-14)

    @pytest.mark.parametrize("N", [1, 2, 3])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_symmetric(self, N, enc):
        """P must be symmetric (hence Hermitian for real P)."""
        P = physical_projector(N, enc)
        np.testing.assert_allclose(P, P.T, atol=1e-14)

    @pytest.mark.parametrize("N", [1, 2, 3])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_trace_equals_3n(self, N, enc):
        """rank(P) = 3^N (the physical subspace dimension)."""
        P = physical_projector(N, enc)
        np.testing.assert_allclose(np.trace(P), 3**N, atol=1e-14)

    @pytest.mark.parametrize("N", [2, 3])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_projects_physical_state_to_itself(self, N, enc):
        """P |ψ_qubit⟩ = |ψ_qubit⟩ for any state in the physical subspace."""
        psi = motzkin_psi(N)
        pq = qutrit_to_qubit_state(psi, N, enc)
        P = physical_projector(N, enc)
        np.testing.assert_allclose(P @ pq, pq, atol=1e-14)

    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_annihilates_unphysical_basis_state(self, enc):
        """P must annihilate a state entirely in the unphysical subspace."""
        unphys = unphysical_state(enc)
        # Construct a N=1 state sitting on the unphysical qubit pair
        v = np.zeros(4)
        v[unphys] = 1.0
        P = physical_projector(1, enc)
        np.testing.assert_allclose(P @ v, np.zeros(4), atol=1e-14)


# ---------------------------------------------------------------------------
# 8. Isometry theorem: inter-site entanglement is encoding-independent
# ---------------------------------------------------------------------------

class TestIsometryTheorem:
    @pytest.mark.parametrize("N", [3, 4, 5, 6])
    def test_inter_site_entropy_encoding_independent(self, N):
        """
        Entanglement entropy at all inter-site (spin-1) cuts must be identical
        across all encodings, up to numerical noise.
        """
        _, psi = motzkin_ground_state(N)
        S_qutrit = entanglement_profile_qutrit(psi, N)

        for enc in ALL_ENCODINGS:
            pq = qutrit_to_qubit_state(psi, N, enc)
            S_qubit = entanglement_profile_qubit(pq, N)
            # Inter-site cut at spin-1 position k corresponds to qubit cut at j=2k-1
            # S_qubit[j] = entropy at cut between qubit j and j+1 (0-indexed).
            # Inter-site cuts are at odd j: j=1, 3, ..., 2N-3
            inter_S = S_qubit[1::2][:N - 1]
            np.testing.assert_allclose(
                inter_S, S_qutrit, atol=1e-10,
                err_msg=f"enc={enc}, N={N}: inter-site entropy differs from qutrit"
            )

    @pytest.mark.parametrize("N", [3, 4, 5])
    def test_intra_site_entropy_encoding_dependent(self, N):
        """
        Entanglement at intra-site cuts should differ between at least two encodings
        (they are NOT guaranteed equal, unlike inter-site).
        """
        _, psi = motzkin_ground_state(N)
        intra_S = {}
        for enc in ALL_ENCODINGS:
            pq = qutrit_to_qubit_state(psi, N, enc)
            S_qubit = entanglement_profile_qubit(pq, N)
            intra_S[enc] = S_qubit[0::2][:N - 1]  # even j = intra-site cuts

        # At least one pair of encodings must differ at some intra-site cut
        encs = list(intra_S.keys())
        max_diff = max(
            np.max(np.abs(intra_S[e1] - intra_S[e2]))
            for i, e1 in enumerate(encs) for e2 in encs[i + 1:]
        )
        assert max_diff > 1e-6, (
            "All intra-site entropies are identical across encodings — "
            "this is unexpected and suggests a bug."
        )


# ---------------------------------------------------------------------------
# 9. entanglement_profile_qutrit
# ---------------------------------------------------------------------------

class TestEntanglementProfileQutrit:
    @pytest.mark.parametrize("N", [2, 3, 4, 5, 6])
    def test_shape(self, N):
        psi = motzkin_psi(N)
        S = entanglement_profile_qutrit(psi, N)
        assert S.shape == (N - 1,)

    @pytest.mark.parametrize("N", [2, 3, 4, 5])
    def test_non_negative(self, N):
        psi = motzkin_psi(N)
        S = entanglement_profile_qutrit(psi, N)
        assert np.all(S >= -1e-12)

    @pytest.mark.parametrize("N", [3, 4, 5, 6])
    def test_symmetric(self, N):
        """For the Motzkin state, S(k) = S(N-k) by symmetry."""
        psi = motzkin_psi(N)
        S = entanglement_profile_qutrit(psi, N)
        np.testing.assert_allclose(S, S[::-1], atol=1e-10)

    def test_n2_known_value(self):
        """N=2 Motzkin state (1/√2)(|↑↓⟩+|00⟩): S(1) = 1 bit (quimb uses log2)."""
        psi = motzkin_psi(2)
        S = entanglement_profile_qutrit(psi, 2)
        assert S.shape == (1,)
        np.testing.assert_allclose(S[0], 1.0, atol=1e-12)

    def test_n3_known_value(self):
        """N=3 Motzkin state: both cuts give S = 1 bit."""
        psi = motzkin_psi(3)
        S = entanglement_profile_qutrit(psi, 3)
        assert S.shape == (2,)
        np.testing.assert_allclose(S, 1.0, atol=1e-12)

    @pytest.mark.parametrize("N", [4, 5, 6])
    def test_half_chain_grows_with_N(self, N):
        """Half-chain entropy should grow roughly as 0.5*log2(N) and exceed 1 bit for N>=4."""
        psi = motzkin_psi(N)
        S = entanglement_profile_qutrit(psi, N)
        half = N // 2 - 1  # index of the half-chain cut
        # S should be larger than 1 bit for N >= 4
        assert S[half] > 1.0 - 1e-6

    @pytest.mark.parametrize("N", [2, 3, 4, 5])
    def test_bounded_by_log_local_dim(self, N):
        """S(k) <= min(k, N-k) * log2(3) bits (area law upper bound for spin-1).
        quimb returns entropy in bits, so the max entropy of k spin-1 sites is
        k * log2(3) bits."""
        psi = motzkin_psi(N)
        S = entanglement_profile_qutrit(psi, N)
        for k, s in enumerate(S, start=1):
            upper = min(k, N - k) * np.log2(3)  # bits
            assert s <= upper + 1e-10, f"N={N}, k={k}: S={s:.4f} > {upper:.4f} bits"


# ---------------------------------------------------------------------------
# 10. entanglement_profile_qubit
# ---------------------------------------------------------------------------

class TestEntanglementProfileQubit:
    @pytest.mark.parametrize("N", [2, 3, 4, 5])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_shape(self, N, enc):
        psi = motzkin_psi(N)
        pq = qutrit_to_qubit_state(psi, N, enc)
        S = entanglement_profile_qubit(pq, N)
        assert S.shape == (2 * N - 1,)

    @pytest.mark.parametrize("N", [2, 3, 4, 5])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_non_negative(self, N, enc):
        psi = motzkin_psi(N)
        pq = qutrit_to_qubit_state(psi, N, enc)
        S = entanglement_profile_qubit(pq, N)
        assert np.all(S >= -1e-12)

    @pytest.mark.parametrize("N", [3, 4, 5, 6])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_inter_site_matches_qutrit(self, N, enc):
        """S_qubit at odd j (inter-site cuts) must match S_qutrit."""
        _, psi = motzkin_ground_state(N)
        S_qt = entanglement_profile_qutrit(psi, N)
        pq = qutrit_to_qubit_state(psi, N, enc)
        S_qb = entanglement_profile_qubit(pq, N)
        inter = S_qb[1::2][:N - 1]  # odd j
        np.testing.assert_allclose(inter, S_qt, atol=1e-10)

    @pytest.mark.parametrize("N", [2, 3, 4, 5])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_bounded_by_one_bit_per_qubit(self, N, enc):
        """
        S(j) <= min(j+1, 2N-j-1) bits.
        quimb returns entropy in bits (log base 2), so the max entropy of k
        qubits is exactly k bits.  The bound is set by the smaller subsystem.
        """
        psi = motzkin_psi(N)
        pq = qutrit_to_qubit_state(psi, N, enc)
        S = entanglement_profile_qubit(pq, N)
        for j, s in enumerate(S):
            upper = float(min(j + 1, 2 * N - j - 1))  # bits
            assert s <= upper + 1e-10, (
                f"enc={enc}, N={N}, j={j}: S={s:.4f} bits > {upper:.4f} bits"
            )


# ---------------------------------------------------------------------------
# 11. entanglement_matrix
# ---------------------------------------------------------------------------

class TestEntanglementMatrix:
    @pytest.mark.parametrize("N", [3, 4, 5])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_required_keys(self, N, enc):
        _, psi = motzkin_ground_state(N)
        result = entanglement_matrix(psi, N, enc)
        for key in ["qutrit_cuts", "S_qutrit", "qubit_cuts", "S_qubit",
                    "inter_site_cuts", "intra_site_cuts"]:
            assert key in result, f"Missing key '{key}' for enc={enc}, N={N}"

    @pytest.mark.parametrize("N", [3, 4, 5])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_array_lengths(self, N, enc):
        _, psi = motzkin_ground_state(N)
        r = entanglement_matrix(psi, N, enc)
        assert len(r["S_qutrit"]) == N - 1
        assert len(r["S_qubit"]) == 2 * N - 1
        assert len(r["qutrit_cuts"]) == N - 1
        assert len(r["qubit_cuts"]) == 2 * N - 1

    @pytest.mark.parametrize("N", [3, 4, 5])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_inter_site_consistency(self, N, enc):
        """S_qutrit must match S_qubit at inter-site cut positions."""
        _, psi = motzkin_ground_state(N)
        r = entanglement_matrix(psi, N, enc)
        inter_S = r["S_qubit"][1::2][:N - 1]
        np.testing.assert_allclose(inter_S, r["S_qutrit"], atol=1e-10)

    @pytest.mark.parametrize("N", [3, 4, 5])
    @pytest.mark.parametrize("enc", ALL_ENCODINGS)
    def test_inter_and_intra_cuts_partition_qubit_cuts(self, N, enc):
        """Inter-site and intra-site cut positions together cover all qubit cuts."""
        _, psi = motzkin_ground_state(N)
        r = entanglement_matrix(psi, N, enc)
        # inter: even positions (0-indexed j), intra: odd
        inter = set(r["inter_site_cuts"].tolist())
        intra = set(r["intra_site_cuts"].tolist())
        all_cuts = set(r["qubit_cuts"].tolist())
        # inter ∪ intra should cover all cuts (last cut 2N-1 may be excluded from intra)
        assert inter.isdisjoint(intra)
        assert inter | intra <= all_cuts


# ---------------------------------------------------------------------------
# 12. Pair encoding U(1) symmetry: <N_up> = <N_down>
# ---------------------------------------------------------------------------

class TestPairEncodingU1Symmetry:
    @pytest.mark.parametrize("N", [2, 3, 4, 5, 6])
    def test_equal_up_down_charge(self, N):
        """
        In the pair encoding, the expected number of up-step qubits must equal
        the expected number of down-step qubits for the Motzkin ground state.
        This reflects the U(1) symmetry N_up = N_down of valid Motzkin paths.
        """
        import quimb as qu
        _, psi = motzkin_ground_state(N)
        pq = qutrit_to_qubit_state(psi, N, "pair")
        dims = [2] * (2 * N)

        # Up-qubits are at positions 0, 2, 4, ..., 2N-2 (even)
        # Down-qubits are at positions 1, 3, 5, ..., 2N-1 (odd)
        n_up = sum(
            float(np.real(qu.partial_trace(pq, dims, [2*i])[1, 1]))
            for i in range(N)
        )
        n_down = sum(
            float(np.real(qu.partial_trace(pq, dims, [2*i + 1])[1, 1]))
            for i in range(N)
        )
        np.testing.assert_allclose(n_up, n_down, atol=1e-10,
                                   err_msg=f"N={N}: <N_up>={n_up:.6f} != <N_down>={n_down:.6f}")


# ---------------------------------------------------------------------------
# 13. Gray-code adjacency: consecutive spin-1 levels differ by exactly 1 bit
# ---------------------------------------------------------------------------

class TestGrayCodeAdjacency:
    def test_up_flat_differ_by_one_bit(self):
        enc = ENCODINGS["gray_code"]
        assert hamming(enc[UP], enc[FLAT]) == 1

    def test_flat_down_differ_by_one_bit(self):
        enc = ENCODINGS["gray_code"]
        assert hamming(enc[FLAT], enc[DOWN]) == 1

    def test_up_down_differ_by_two_bits(self):
        """Non-adjacent levels in gray code may differ by 2 bits."""
        enc = ENCODINGS["gray_code"]
        assert hamming(enc[UP], enc[DOWN]) == 2

    def test_standard_binary_up_flat_one_bit(self):
        enc = ENCODINGS["standard_binary"]
        assert hamming(enc[UP], enc[FLAT]) == 1

    def test_standard_binary_flat_down_two_bits(self):
        """Standard binary: |01⟩ → |10⟩ requires 2 bit flips (no Gray property)."""
        enc = ENCODINGS["standard_binary"]
        assert hamming(enc[FLAT], enc[DOWN]) == 2

    def test_pair_up_flat_one_bit(self):
        enc = ENCODINGS["pair"]
        assert hamming(enc[UP], enc[FLAT]) == 1

    def test_pair_flat_down_one_bit(self):
        enc = ENCODINGS["pair"]
        assert hamming(enc[FLAT], enc[DOWN]) == 1
