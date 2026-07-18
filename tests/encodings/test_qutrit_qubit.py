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

import unittest

import numpy as np

from spin_chain_state_prep.reference.motzkin import motzkin_ground_state, analytical_motzkin_state
from spin_chain_state_prep.encodings.qutrit_qubit import (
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

class TestEncodingTables(unittest.TestCase):
    def test_three_physical_states(self):
        for enc in ALL_ENCODINGS:
            with self.subTest(enc=enc):
                table = ENCODINGS[enc]
                self.assertEqual(set(table.keys()), {UP, FLAT, DOWN})

    def test_qubit_values_in_range(self):
        for enc in ALL_ENCODINGS:
            with self.subTest(enc=enc):
                for v in ENCODINGS[enc].values():
                    self.assertGreaterEqual(v, 0)
                    self.assertLessEqual(v, 3)

    def test_no_collision(self):
        for enc in ALL_ENCODINGS:
            with self.subTest(enc=enc):
                values = list(ENCODINGS[enc].values())
                self.assertEqual(len(values), len(set(values)))

    def test_exactly_one_unphysical(self):
        for enc in ALL_ENCODINGS:
            with self.subTest(enc=enc):
                used = set(ENCODINGS[enc].values())
                unused = set(range(4)) - used
                self.assertEqual(len(unused), 1)

    def test_standard_binary_values(self):
        enc = ENCODINGS["standard_binary"]
        self.assertEqual(enc[UP], 0b00)
        self.assertEqual(enc[FLAT], 0b01)
        self.assertEqual(enc[DOWN], 0b10)

    def test_gray_code_values(self):
        enc = ENCODINGS["gray_code"]
        self.assertEqual(enc[UP], 0b00)
        self.assertEqual(enc[FLAT], 0b01)
        self.assertEqual(enc[DOWN], 0b11)

    def test_pair_values(self):
        enc = ENCODINGS["pair"]
        self.assertEqual(enc[UP], 0b10)
        self.assertEqual(enc[FLAT], 0b00)
        self.assertEqual(enc[DOWN], 0b01)

    def test_unphysical_state_values(self):
        self.assertEqual(unphysical_state("standard_binary"), 0b11)
        self.assertEqual(unphysical_state("gray_code"), 0b10)
        self.assertEqual(unphysical_state("pair"), 0b11)


# ---------------------------------------------------------------------------
# 2. Unknown encoding raises ValueError
# ---------------------------------------------------------------------------

class TestUnknownEncoding(unittest.TestCase):
    def test_get_enc_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown encoding"):
            _get_enc("nonexistent")

    def test_qutrit_to_qubit_raises(self):
        psi = motzkin_psi(2)
        with self.assertRaises(ValueError):
            qutrit_to_qubit_state(psi, 2, "bad_encoding")

    def test_qubit_to_qutrit_raises(self):
        psi = motzkin_psi(2)
        pq = qutrit_to_qubit_state(psi, 2, "pair")
        with self.assertRaises(ValueError):
            qubit_to_qutrit_state(pq, 2, "bad_encoding")

    def test_unphysical_state_raises(self):
        with self.assertRaises(ValueError):
            unphysical_state("bad")


# ---------------------------------------------------------------------------
# 3. Single-site explicit embeddings
# ---------------------------------------------------------------------------

class TestSingleSiteEmbedding(unittest.TestCase):
    """
    For N=1, a single qutrit basis state |σ⟩ should map to the
    expected 4-dimensional qubit vector.
    """
    def test_single_basis_state(self):
        for enc_name in ALL_ENCODINGS:
            for spin in [UP, FLAT, DOWN]:
                with self.subTest(enc=enc_name, spin=spin):
                    psi = np.zeros(3)
                    psi[spin] = 1.0
                    pq = qutrit_to_qubit_state(psi, 1, enc_name)
                    self.assertEqual(pq.shape, (4,))
                    expected_qubit_idx = ENCODINGS[enc_name][spin]
                    expected = np.zeros(4)
                    expected[expected_qubit_idx] = 1.0
                    np.testing.assert_array_equal(pq, expected)

    def test_unphysical_has_zero_amplitude(self):
        for enc_name in ALL_ENCODINGS:
            with self.subTest(enc=enc_name):
                for spin in [UP, FLAT, DOWN]:
                    psi = np.zeros(3)
                    psi[spin] = 1.0
                    pq = qutrit_to_qubit_state(psi, 1, enc_name)
                    unphys = unphysical_state(enc_name)
                    self.assertEqual(pq[unphys], 0.0)


# ---------------------------------------------------------------------------
# 4. qutrit_to_qubit_state
# ---------------------------------------------------------------------------

class TestQutritToQubitState(unittest.TestCase):
    def test_output_shape(self):
        for N in [2, 3, 4, 5]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_psi(N)
                    pq = qutrit_to_qubit_state(psi, N, enc)
                    self.assertEqual(pq.shape, (4**N,))

    def test_norm_preserved(self):
        for N in [2, 3, 4, 5]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_psi(N)
                    pq = qutrit_to_qubit_state(psi, N, enc)
                    np.testing.assert_allclose(np.linalg.norm(pq), 1.0, atol=1e-14)

    def test_unphysical_amplitude_zero(self):
        for N in [2, 3, 4]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_psi(N)
                    pq = qutrit_to_qubit_state(psi, N, enc)
                    unphys = unphysical_state(enc)
                    for idx, amp in enumerate(pq):
                        if abs(amp) > 1e-14:
                            tmp = idx
                            for _ in range(N):
                                pair = tmp % 4
                                tmp //= 4
                                self.assertNotEqual(
                                    pair, unphys,
                                    f"enc={enc}, N={N}: qubit index {idx} contains unphysical "
                                    f"state |{unphys:02b}⟩ but has amplitude {amp:.3e}"
                                )

    def test_exactly_3n_nonzero_for_full_support_state(self):
        """
        The equal superposition over all 3^N qutrit basis states has exactly
        3^N non-zero entries in the qubit representation.
        """
        for N in [2, 3, 4]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    psi_full = np.ones(3**N, dtype=float) / np.sqrt(3**N)
                    pq = qutrit_to_qubit_state(psi_full, N, enc)
                    n_nonzero = int(np.sum(np.abs(pq) > 1e-14))
                    self.assertEqual(n_nonzero, 3**N)

    def test_complex_dtype_preserved(self):
        psi = motzkin_psi(2).astype(complex)
        psi[0] *= 1j
        pq = qutrit_to_qubit_state(psi, 2, "pair")
        self.assertEqual(pq.dtype, complex)
        np.testing.assert_allclose(np.linalg.norm(pq), 1.0, atol=1e-14)

    def test_zero_state_maps_to_zero(self):
        psi = np.zeros(9)
        pq = qutrit_to_qubit_state(psi, 2, "pair")
        np.testing.assert_array_equal(pq, np.zeros(16))


# ---------------------------------------------------------------------------
# 5. qubit_to_qutrit_state
# ---------------------------------------------------------------------------

class TestQubitToQutritState(unittest.TestCase):
    def test_round_trip_exact(self):
        for N in [2, 3, 4, 5]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_psi(N)
                    pq = qutrit_to_qubit_state(psi, N, enc)
                    psi_rt = qubit_to_qutrit_state(pq, N, enc)
                    np.testing.assert_allclose(psi_rt, psi, atol=1e-14)

    def test_round_trip_norm(self):
        for N in [2, 3, 4, 5]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_psi(N)
                    pq = qutrit_to_qubit_state(psi, N, enc)
                    psi_rt = qubit_to_qutrit_state(pq, N, enc)
                    np.testing.assert_allclose(np.linalg.norm(psi_rt), 1.0, atol=1e-14)

    def test_raises_on_unphysical_amplitude(self):
        for enc in ALL_ENCODINGS:
            with self.subTest(enc=enc):
                unphys = unphysical_state(enc)
                pq = np.zeros(4**2)
                pq[unphys] = 0.5
                pq /= np.linalg.norm(pq)
                with self.assertRaisesRegex(ValueError, "[Uu]nphysical"):
                    qubit_to_qutrit_state(pq, 2, enc)

    def test_output_shape(self):
        for N in [2, 3, 4, 5]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_psi(N)
                    pq = qutrit_to_qubit_state(psi, N, enc)
                    psi_rt = qubit_to_qutrit_state(pq, N, enc)
                    self.assertEqual(psi_rt.shape, (3**N,))


# ---------------------------------------------------------------------------
# 6. physical_subspace_mask
# ---------------------------------------------------------------------------

class TestPhysicalSubspaceMask(unittest.TestCase):
    def test_size(self):
        for N in [1, 2, 3, 4]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    mask = physical_subspace_mask(N, enc)
                    self.assertEqual(mask.shape, (3**N,))

    def test_no_duplicates(self):
        for N in [1, 2, 3, 4]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    mask = physical_subspace_mask(N, enc)
                    self.assertEqual(len(mask), len(set(mask.tolist())))

    def test_mask_matches_nonzero_of_state(self):
        for N in [2, 3, 4]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_psi(N)
                    pq = qutrit_to_qubit_state(psi, N, enc)
                    nonzero_idx = set(np.flatnonzero(np.abs(pq) > 1e-14))
                    mask_idx = set(physical_subspace_mask(N, enc).tolist())
                    self.assertTrue(nonzero_idx <= mask_idx)

    def test_all_indices_in_valid_range(self):
        for N in [1, 2, 3]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    mask = physical_subspace_mask(N, enc)
                    self.assertTrue(np.all(mask >= 0))
                    self.assertTrue(np.all(mask < 4**N))

    def test_no_unphysical_in_mask(self):
        for N in [1, 2, 3]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    unphys = unphysical_state(enc)
                    mask = physical_subspace_mask(N, enc)
                    for idx in mask:
                        tmp = idx
                        for _ in range(N):
                            pair = tmp % 4
                            tmp //= 4
                            self.assertNotEqual(
                                pair, unphys,
                                f"enc={enc}, N={N}: mask contains index {idx} "
                                f"with unphysical pattern |{unphys:02b}⟩"
                            )


# ---------------------------------------------------------------------------
# 7. physical_projector
# ---------------------------------------------------------------------------

class TestPhysicalProjector(unittest.TestCase):
    def test_shape(self):
        for N in [1, 2, 3]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    P = physical_projector(N, enc)
                    self.assertEqual(P.shape, (4**N, 4**N))

    def test_idempotent(self):
        for N in [1, 2, 3]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    P = physical_projector(N, enc)
                    np.testing.assert_allclose(P @ P, P, atol=1e-14)

    def test_symmetric(self):
        for N in [1, 2, 3]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    P = physical_projector(N, enc)
                    np.testing.assert_allclose(P, P.T, atol=1e-14)

    def test_trace_equals_3n(self):
        for N in [1, 2, 3]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    P = physical_projector(N, enc)
                    np.testing.assert_allclose(np.trace(P), 3**N, atol=1e-14)

    def test_projects_physical_state_to_itself(self):
        for N in [2, 3]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_psi(N)
                    pq = qutrit_to_qubit_state(psi, N, enc)
                    P = physical_projector(N, enc)
                    np.testing.assert_allclose(P @ pq, pq, atol=1e-14)

    def test_annihilates_unphysical_basis_state(self):
        for enc in ALL_ENCODINGS:
            with self.subTest(enc=enc):
                unphys = unphysical_state(enc)
                v = np.zeros(4)
                v[unphys] = 1.0
                P = physical_projector(1, enc)
                np.testing.assert_allclose(P @ v, np.zeros(4), atol=1e-14)


# ---------------------------------------------------------------------------
# 8. Isometry theorem: inter-site entanglement is encoding-independent
# ---------------------------------------------------------------------------

class TestIsometryTheorem(unittest.TestCase):
    def test_inter_site_entropy_encoding_independent(self):
        """
        Entanglement entropy at all inter-site (spin-1) cuts must be identical
        across all encodings, up to numerical noise.
        """
        for N in [3, 4, 5, 6]:
            with self.subTest(N=N):
                _, psi = motzkin_ground_state(N)
                S_qutrit = entanglement_profile_qutrit(psi, N)

                for enc in ALL_ENCODINGS:
                    pq = qutrit_to_qubit_state(psi, N, enc)
                    S_qubit = entanglement_profile_qubit(pq, N)
                    inter_S = S_qubit[1::2][:N - 1]
                    np.testing.assert_allclose(
                        inter_S, S_qutrit, atol=1e-10,
                        err_msg=f"enc={enc}, N={N}: inter-site entropy differs from qutrit"
                    )

    def test_intra_site_entropy_encoding_dependent(self):
        """
        Entanglement at intra-site cuts should differ between at least two encodings
        (they are NOT guaranteed equal, unlike inter-site).
        """
        for N in [3, 4, 5]:
            with self.subTest(N=N):
                _, psi = motzkin_ground_state(N)
                intra_S = {}
                for enc in ALL_ENCODINGS:
                    pq = qutrit_to_qubit_state(psi, N, enc)
                    S_qubit = entanglement_profile_qubit(pq, N)
                    intra_S[enc] = S_qubit[0::2][:N - 1]

                encs = list(intra_S.keys())
                max_diff = max(
                    np.max(np.abs(intra_S[e1] - intra_S[e2]))
                    for i, e1 in enumerate(encs) for e2 in encs[i + 1:]
                )
                self.assertGreater(max_diff, 1e-6,
                                   "All intra-site entropies are identical across encodings — "
                                   "this is unexpected and suggests a bug.")


# ---------------------------------------------------------------------------
# 9. entanglement_profile_qutrit
# ---------------------------------------------------------------------------

class TestEntanglementProfileQutrit(unittest.TestCase):
    def test_shape(self):
        for N in [2, 3, 4, 5, 6]:
            with self.subTest(N=N):
                psi = motzkin_psi(N)
                S = entanglement_profile_qutrit(psi, N)
                self.assertEqual(S.shape, (N - 1,))

    def test_non_negative(self):
        for N in [2, 3, 4, 5]:
            with self.subTest(N=N):
                psi = motzkin_psi(N)
                S = entanglement_profile_qutrit(psi, N)
                self.assertTrue(np.all(S >= -1e-12))

    def test_symmetric(self):
        """For the Motzkin state, S(k) = S(N-k) by symmetry."""
        for N in [3, 4, 5, 6]:
            with self.subTest(N=N):
                psi = motzkin_psi(N)
                S = entanglement_profile_qutrit(psi, N)
                np.testing.assert_allclose(S, S[::-1], atol=1e-10)

    def test_n2_known_value(self):
        """N=2 Motzkin state (1/√2)(|↑↓⟩+|00⟩): S(1) = 1 bit (quimb uses log2)."""
        psi = motzkin_psi(2)
        S = entanglement_profile_qutrit(psi, 2)
        self.assertEqual(S.shape, (1,))
        np.testing.assert_allclose(S[0], 1.0, atol=1e-12)

    def test_n3_known_value(self):
        """N=3 Motzkin state: both cuts give S = 1 bit."""
        psi = motzkin_psi(3)
        S = entanglement_profile_qutrit(psi, 3)
        self.assertEqual(S.shape, (2,))
        np.testing.assert_allclose(S, 1.0, atol=1e-12)

    def test_half_chain_grows_with_N(self):
        """Half-chain entropy should grow roughly as 0.5*log2(N) and exceed 1 bit for N>=4."""
        for N in [4, 5, 6]:
            with self.subTest(N=N):
                psi = motzkin_psi(N)
                S = entanglement_profile_qutrit(psi, N)
                half = N // 2 - 1
                self.assertGreater(S[half], 1.0 - 1e-6)

    def test_bounded_by_log_local_dim(self):
        """S(k) <= min(k, N-k) * log2(3) bits (area law upper bound for spin-1)."""
        for N in [2, 3, 4, 5]:
            with self.subTest(N=N):
                psi = motzkin_psi(N)
                S = entanglement_profile_qutrit(psi, N)
                for k, s in enumerate(S, start=1):
                    upper = min(k, N - k) * np.log2(3)
                    self.assertLessEqual(s, upper + 1e-10,
                                         f"N={N}, k={k}: S={s:.4f} > {upper:.4f} bits")


# ---------------------------------------------------------------------------
# 10. entanglement_profile_qubit
# ---------------------------------------------------------------------------

class TestEntanglementProfileQubit(unittest.TestCase):
    def test_shape(self):
        for N in [2, 3, 4, 5]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_psi(N)
                    pq = qutrit_to_qubit_state(psi, N, enc)
                    S = entanglement_profile_qubit(pq, N)
                    self.assertEqual(S.shape, (2 * N - 1,))

    def test_non_negative(self):
        for N in [2, 3, 4, 5]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_psi(N)
                    pq = qutrit_to_qubit_state(psi, N, enc)
                    S = entanglement_profile_qubit(pq, N)
                    self.assertTrue(np.all(S >= -1e-12))

    def test_inter_site_matches_qutrit(self):
        for N in [3, 4, 5, 6]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    _, psi = motzkin_ground_state(N)
                    S_qt = entanglement_profile_qutrit(psi, N)
                    pq = qutrit_to_qubit_state(psi, N, enc)
                    S_qb = entanglement_profile_qubit(pq, N)
                    inter = S_qb[1::2][:N - 1]
                    np.testing.assert_allclose(inter, S_qt, atol=1e-10)

    def test_bounded_by_one_bit_per_qubit(self):
        """S(j) <= min(j+1, 2N-j-1) bits."""
        for N in [2, 3, 4, 5]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_psi(N)
                    pq = qutrit_to_qubit_state(psi, N, enc)
                    S = entanglement_profile_qubit(pq, N)
                    for j, s in enumerate(S):
                        upper = float(min(j + 1, 2 * N - j - 1))
                        self.assertLessEqual(s, upper + 1e-10,
                                             f"enc={enc}, N={N}, j={j}: S={s:.4f} > {upper:.4f} bits")


# ---------------------------------------------------------------------------
# 11. entanglement_matrix
# ---------------------------------------------------------------------------

class TestEntanglementMatrix(unittest.TestCase):
    def test_required_keys(self):
        for N in [3, 4, 5]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    _, psi = motzkin_ground_state(N)
                    result = entanglement_matrix(psi, N, enc)
                    for key in ["qutrit_cuts", "S_qutrit", "qubit_cuts", "S_qubit",
                                "inter_site_cuts", "intra_site_cuts"]:
                        self.assertIn(key, result,
                                      f"Missing key '{key}' for enc={enc}, N={N}")

    def test_array_lengths(self):
        for N in [3, 4, 5]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    _, psi = motzkin_ground_state(N)
                    r = entanglement_matrix(psi, N, enc)
                    self.assertEqual(len(r["S_qutrit"]), N - 1)
                    self.assertEqual(len(r["S_qubit"]), 2 * N - 1)
                    self.assertEqual(len(r["qutrit_cuts"]), N - 1)
                    self.assertEqual(len(r["qubit_cuts"]), 2 * N - 1)

    def test_inter_site_consistency(self):
        for N in [3, 4, 5]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    _, psi = motzkin_ground_state(N)
                    r = entanglement_matrix(psi, N, enc)
                    inter_S = r["S_qubit"][1::2][:N - 1]
                    np.testing.assert_allclose(inter_S, r["S_qutrit"], atol=1e-10)

    def test_inter_and_intra_cuts_partition_qubit_cuts(self):
        for N in [3, 4, 5]:
            for enc in ALL_ENCODINGS:
                with self.subTest(N=N, enc=enc):
                    _, psi = motzkin_ground_state(N)
                    r = entanglement_matrix(psi, N, enc)
                    inter = set(r["inter_site_cuts"].tolist())
                    intra = set(r["intra_site_cuts"].tolist())
                    all_cuts = set(r["qubit_cuts"].tolist())
                    self.assertTrue(inter.isdisjoint(intra))
                    self.assertTrue(inter | intra <= all_cuts)


# ---------------------------------------------------------------------------
# 12. Pair encoding U(1) symmetry: <N_up> = <N_down>
# ---------------------------------------------------------------------------

class TestPairEncodingU1Symmetry(unittest.TestCase):
    def test_equal_up_down_charge(self):
        """
        In the pair encoding, the expected number of up-step qubits must equal
        the expected number of down-step qubits for the Motzkin ground state.
        This reflects the U(1) symmetry N_up = N_down of valid Motzkin paths.
        """
        import quimb as qu
        for N in [2, 3, 4, 5, 6]:
            with self.subTest(N=N):
                _, psi = motzkin_ground_state(N)
                pq = qutrit_to_qubit_state(psi, N, "pair")
                dims = [2] * (2 * N)

                n_up = sum(
                    float(np.real(qu.partial_trace(pq, dims, [2*i])[1, 1]))
                    for i in range(N)
                )
                n_down = sum(
                    float(np.real(qu.partial_trace(pq, dims, [2*i + 1])[1, 1]))
                    for i in range(N)
                )
                np.testing.assert_allclose(
                    n_up, n_down, atol=1e-10,
                    err_msg=f"N={N}: <N_up>={n_up:.6f} != <N_down>={n_down:.6f}"
                )


# ---------------------------------------------------------------------------
# 13. Gray-code adjacency: consecutive spin-1 levels differ by exactly 1 bit
# ---------------------------------------------------------------------------

class TestGrayCodeAdjacency(unittest.TestCase):
    def test_up_flat_differ_by_one_bit(self):
        enc = ENCODINGS["gray_code"]
        self.assertEqual(hamming(enc[UP], enc[FLAT]), 1)

    def test_flat_down_differ_by_one_bit(self):
        enc = ENCODINGS["gray_code"]
        self.assertEqual(hamming(enc[FLAT], enc[DOWN]), 1)

    def test_up_down_differ_by_two_bits(self):
        enc = ENCODINGS["gray_code"]
        self.assertEqual(hamming(enc[UP], enc[DOWN]), 2)

    def test_standard_binary_up_flat_one_bit(self):
        enc = ENCODINGS["standard_binary"]
        self.assertEqual(hamming(enc[UP], enc[FLAT]), 1)

    def test_standard_binary_flat_down_two_bits(self):
        enc = ENCODINGS["standard_binary"]
        self.assertEqual(hamming(enc[FLAT], enc[DOWN]), 2)

    def test_pair_up_flat_one_bit(self):
        enc = ENCODINGS["pair"]
        self.assertEqual(hamming(enc[UP], enc[FLAT]), 1)

    def test_pair_flat_down_one_bit(self):
        enc = ENCODINGS["pair"]
        self.assertEqual(hamming(enc[FLAT], enc[DOWN]), 1)


if __name__ == "__main__":
    unittest.main()
