"""
Tests for src/spin2_qubit.py — spin-2 to qubit encodings and entanglement entropy.

Test categories
---------------
 1. Encoding tables           – values, no collisions, exactly 3 unphysical per site
 2. Unknown encoding          – ValueError on bad name
 3. Single-site embeddings    – explicit qubit index for each spin-2 basis state
 4. spin2_to_qubit_state_3q   – shape, norm, no unphysical amplitude, complex dtype
 5. qubit_to_spin2_state_3q   – round-trip, raises on unphysical amplitude
 6. physical_subspace_mask_3q – size, no duplicates, range, no unphysical states
 7. physical_projector_3q     – idempotent (P²=P), trace = 5^N, symmetric
 8. Isometry theorem (3q)     – inter-site entropy is encoding-independent
 9. entanglement_matrix_3q    – dict keys, array lengths, inter-site consistency
10. Gray-code adjacency       – consecutive spin-2 states differ by exactly 1 bit
11. color_direction structure – direction bits and color bit
12. schwinger structure       – up-qubit, down-qubit, color-qubit semantics
13. One-hot: single-site      – exactly one qubit set per spin-2 basis state
14. One-hot: round-trip       – norm, shape, inverse conversion
15. One-hot: raises           – ValueError on non-one-hot amplitude
16. physical_subspace_mask_onehot – size, no duplicates, only one-hot codes
17. physical_projector_onehot – idempotent, trace = 5^N
18. Isometry theorem (onehot) – inter-site entropy matches 3-qubit result
19. entanglement_matrix_onehot – dict keys, array lengths, inter-site consistency
"""

import unittest

import numpy as np

from spin_chain_state_prep.reference.colored_motzkin import analytical_motzkin_spin2_state
from spin_chain_state_prep.encodings.spin2_qubit import (
    UP1, UP2, FLAT, DOWN1, DOWN2, D_SPIN2,
    ENCODINGS_3Q, ENCODING_ONE_HOT,
    LOCAL_DIM_3Q, LOCAL_DIM_5Q,
    _get_enc_3q,
    unphysical_states_3q,
    spin2_to_qubit_state_3q,
    qubit_to_spin2_state_3q,
    physical_subspace_mask_3q,
    physical_projector_3q,
    spin2_to_qubit_state_onehot,
    qubit_to_spin2_state_onehot,
    physical_subspace_mask_onehot,
    physical_projector_onehot,
    entanglement_profile_spin2,
    entanglement_profile_qubit_3q,
    entanglement_profile_qubit_onehot,
    entanglement_matrix_3q,
    entanglement_matrix_onehot,
)

ALL_ENCODINGS_3Q = list(ENCODINGS_3Q)
ALL_SPIN2_STATES = [UP1, UP2, FLAT, DOWN1, DOWN2]


def motzkin_spin2_psi(N):
    return analytical_motzkin_spin2_state(N)


def hamming3(a: int, b: int) -> int:
    """Hamming distance between two 3-bit integers."""
    return bin(a ^ b).count("1")


# ---------------------------------------------------------------------------
# 1. Encoding tables
# ---------------------------------------------------------------------------

class TestEncodingTables3Q(unittest.TestCase):
    def test_five_physical_states(self):
        for enc in ALL_ENCODINGS_3Q:
            with self.subTest(enc=enc):
                self.assertEqual(set(ENCODINGS_3Q[enc].keys()),
                                 {UP1, UP2, FLAT, DOWN1, DOWN2})

    def test_values_in_range(self):
        for enc in ALL_ENCODINGS_3Q:
            with self.subTest(enc=enc):
                for v in ENCODINGS_3Q[enc].values():
                    self.assertGreaterEqual(v, 0)
                    self.assertLessEqual(v, 7)

    def test_no_collision(self):
        for enc in ALL_ENCODINGS_3Q:
            with self.subTest(enc=enc):
                values = list(ENCODINGS_3Q[enc].values())
                self.assertEqual(len(values), len(set(values)))

    def test_exactly_three_unphysical(self):
        for enc in ALL_ENCODINGS_3Q:
            with self.subTest(enc=enc):
                unused = set(range(8)) - set(ENCODINGS_3Q[enc].values())
                self.assertEqual(len(unused), 3)

    def test_standard_binary_values(self):
        enc = ENCODINGS_3Q["standard_binary"]
        self.assertEqual(enc[UP1],   0b000)
        self.assertEqual(enc[UP2],   0b001)
        self.assertEqual(enc[FLAT],  0b010)
        self.assertEqual(enc[DOWN1], 0b011)
        self.assertEqual(enc[DOWN2], 0b100)

    def test_gray_code_values(self):
        enc = ENCODINGS_3Q["gray_code"]
        self.assertEqual(enc[UP1],   0b000)
        self.assertEqual(enc[UP2],   0b001)
        self.assertEqual(enc[FLAT],  0b011)
        self.assertEqual(enc[DOWN1], 0b010)
        self.assertEqual(enc[DOWN2], 0b110)

    def test_color_direction_values(self):
        enc = ENCODINGS_3Q["color_direction"]
        self.assertEqual(enc[FLAT],  0b000)
        self.assertEqual(enc[UP1],   0b010)
        self.assertEqual(enc[UP2],   0b011)
        self.assertEqual(enc[DOWN1], 0b100)
        self.assertEqual(enc[DOWN2], 0b101)

    def test_schwinger_values(self):
        enc = ENCODINGS_3Q["schwinger"]
        self.assertEqual(enc[FLAT],  0b000)
        self.assertEqual(enc[UP1],   0b001)
        self.assertEqual(enc[DOWN1], 0b010)
        self.assertEqual(enc[UP2],   0b101)
        self.assertEqual(enc[DOWN2], 0b110)

    def test_unphysical_states_3q_count(self):
        for enc in ALL_ENCODINGS_3Q:
            with self.subTest(enc=enc):
                u = unphysical_states_3q(enc)
                self.assertEqual(len(u), 3)
                self.assertTrue(all(0 <= v <= 7 for v in u))


# ---------------------------------------------------------------------------
# 2. Unknown encoding raises ValueError
# ---------------------------------------------------------------------------

class TestUnknownEncoding3Q(unittest.TestCase):
    def test_get_enc_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            _get_enc_3q("nonexistent")

    def test_embed_raises(self):
        psi = motzkin_spin2_psi(2)
        with self.assertRaises(ValueError):
            spin2_to_qubit_state_3q(psi, 2, "bad_encoding")

    def test_inverse_raises(self):
        psi = motzkin_spin2_psi(2)
        pq = spin2_to_qubit_state_3q(psi, 2, "gray_code")
        with self.assertRaises(ValueError):
            qubit_to_spin2_state_3q(pq, 2, "bad_encoding")


# ---------------------------------------------------------------------------
# 3. Single-site embeddings
# ---------------------------------------------------------------------------

class TestSingleSiteEmbedding3Q(unittest.TestCase):
    def test_basis_state_maps_to_correct_qubit_index(self):
        for enc_name in ALL_ENCODINGS_3Q:
            for spin in ALL_SPIN2_STATES:
                with self.subTest(enc=enc_name, spin=spin):
                    psi = np.zeros(D_SPIN2)
                    psi[spin] = 1.0
                    pq = spin2_to_qubit_state_3q(psi, 1, enc_name)
                    self.assertEqual(pq.shape, (LOCAL_DIM_3Q,))
                    expected = np.zeros(LOCAL_DIM_3Q)
                    expected[ENCODINGS_3Q[enc_name][spin]] = 1.0
                    np.testing.assert_array_equal(pq, expected)

    def test_unphysical_indices_have_zero_amplitude(self):
        for enc_name in ALL_ENCODINGS_3Q:
            for spin in ALL_SPIN2_STATES:
                with self.subTest(enc=enc_name, spin=spin):
                    psi = np.zeros(D_SPIN2)
                    psi[spin] = 1.0
                    pq = spin2_to_qubit_state_3q(psi, 1, enc_name)
                    for u in unphysical_states_3q(enc_name):
                        self.assertEqual(pq[u], 0.0)


# ---------------------------------------------------------------------------
# 4. spin2_to_qubit_state_3q
# ---------------------------------------------------------------------------

class TestSpin2ToQubitState3Q(unittest.TestCase):
    def test_output_shape(self):
        for N in [2, 3, 4]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_spin2_psi(N)
                    pq = spin2_to_qubit_state_3q(psi, N, enc)
                    self.assertEqual(pq.shape, (LOCAL_DIM_3Q ** N,))

    def test_norm_preserved(self):
        for N in [2, 3, 4]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_spin2_psi(N)
                    pq = spin2_to_qubit_state_3q(psi, N, enc)
                    np.testing.assert_allclose(np.linalg.norm(pq), 1.0, atol=1e-14)

    def test_no_unphysical_amplitude(self):
        for N in [2, 3]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_spin2_psi(N)
                    pq = spin2_to_qubit_state_3q(psi, N, enc)
                    unphys = set(unphysical_states_3q(enc))
                    for idx, amp in enumerate(pq):
                        if abs(amp) > 1e-14:
                            tmp = idx
                            for _ in range(N):
                                triple = tmp % LOCAL_DIM_3Q
                                tmp //= LOCAL_DIM_3Q
                                self.assertNotIn(
                                    triple, unphys,
                                    f"enc={enc}, N={N}: index {idx} contains "
                                    f"unphysical |{triple:03b}⟩ with amp {amp:.3e}"
                                )

    def test_exactly_5n_nonzero_for_full_support(self):
        for N in [2, 3]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    psi_full = np.ones(D_SPIN2 ** N) / np.sqrt(D_SPIN2 ** N)
                    pq = spin2_to_qubit_state_3q(psi_full, N, enc)
                    n_nonzero = int(np.sum(np.abs(pq) > 1e-14))
                    self.assertEqual(n_nonzero, D_SPIN2 ** N)

    def test_complex_dtype_preserved(self):
        psi = motzkin_spin2_psi(2).astype(complex)
        psi[0] *= 1j
        pq = spin2_to_qubit_state_3q(psi, 2, "gray_code")
        self.assertEqual(pq.dtype, complex)
        np.testing.assert_allclose(np.linalg.norm(pq), 1.0, atol=1e-14)

    def test_zero_state_maps_to_zero(self):
        psi = np.zeros(D_SPIN2 ** 2)
        pq = spin2_to_qubit_state_3q(psi, 2, "gray_code")
        np.testing.assert_array_equal(pq, np.zeros(LOCAL_DIM_3Q ** 2))


# ---------------------------------------------------------------------------
# 5. qubit_to_spin2_state_3q
# ---------------------------------------------------------------------------

class TestQubitToSpin2State3Q(unittest.TestCase):
    def test_round_trip(self):
        for N in [2, 3, 4]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_spin2_psi(N)
                    pq = spin2_to_qubit_state_3q(psi, N, enc)
                    psi_rt = qubit_to_spin2_state_3q(pq, N, enc)
                    np.testing.assert_allclose(psi_rt, psi, atol=1e-14)

    def test_output_shape(self):
        for N in [2, 3, 4]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_spin2_psi(N)
                    pq = spin2_to_qubit_state_3q(psi, N, enc)
                    psi_rt = qubit_to_spin2_state_3q(pq, N, enc)
                    self.assertEqual(psi_rt.shape, (D_SPIN2 ** N,))

    def test_raises_on_unphysical_amplitude(self):
        for enc in ALL_ENCODINGS_3Q:
            with self.subTest(enc=enc):
                unphys = unphysical_states_3q(enc)[0]
                pq = np.zeros(LOCAL_DIM_3Q ** 2)
                pq[unphys] = 1.0
                with self.assertRaisesRegex(ValueError, "[Uu]nphysical"):
                    qubit_to_spin2_state_3q(pq, 2, enc)


# ---------------------------------------------------------------------------
# 6. physical_subspace_mask_3q
# ---------------------------------------------------------------------------

class TestPhysicalSubspaceMask3Q(unittest.TestCase):
    def test_size(self):
        for N in [1, 2, 3]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    mask = physical_subspace_mask_3q(N, enc)
                    self.assertEqual(mask.shape, (D_SPIN2 ** N,))

    def test_no_duplicates(self):
        for N in [1, 2, 3]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    mask = physical_subspace_mask_3q(N, enc)
                    self.assertEqual(len(mask), len(set(mask.tolist())))

    def test_range(self):
        for N in [1, 2, 3]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    mask = physical_subspace_mask_3q(N, enc)
                    self.assertTrue(np.all(mask >= 0))
                    self.assertTrue(np.all(mask < LOCAL_DIM_3Q ** N))

    def test_no_unphysical_in_mask(self):
        for N in [1, 2, 3]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    unphys = set(unphysical_states_3q(enc))
                    for idx in physical_subspace_mask_3q(N, enc):
                        tmp = idx
                        for _ in range(N):
                            triple = tmp % LOCAL_DIM_3Q
                            tmp //= LOCAL_DIM_3Q
                            self.assertNotIn(triple, unphys)

    def test_mask_covers_nonzero_amplitudes(self):
        for N in [2, 3]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_spin2_psi(N)
                    pq = spin2_to_qubit_state_3q(psi, N, enc)
                    nonzero = set(np.flatnonzero(np.abs(pq) > 1e-14))
                    mask_set = set(physical_subspace_mask_3q(N, enc).tolist())
                    self.assertTrue(nonzero <= mask_set)


# ---------------------------------------------------------------------------
# 7. physical_projector_3q
# ---------------------------------------------------------------------------

class TestPhysicalProjector3Q(unittest.TestCase):
    def test_shape(self):
        for N in [1, 2]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    P = physical_projector_3q(N, enc)
                    self.assertEqual(P.shape, (LOCAL_DIM_3Q ** N, LOCAL_DIM_3Q ** N))

    def test_idempotent(self):
        for N in [1, 2]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    P = physical_projector_3q(N, enc)
                    np.testing.assert_allclose(P @ P, P, atol=1e-14)

    def test_symmetric(self):
        for N in [1, 2]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    P = physical_projector_3q(N, enc)
                    np.testing.assert_allclose(P, P.T, atol=1e-14)

    def test_trace_equals_5n(self):
        for N in [1, 2]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    P = physical_projector_3q(N, enc)
                    np.testing.assert_allclose(np.trace(P), D_SPIN2 ** N, atol=1e-14)

    def test_projects_physical_state_to_itself(self):
        for N in [2, 3]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_spin2_psi(N)
                    pq = spin2_to_qubit_state_3q(psi, N, enc)
                    P = physical_projector_3q(N, enc)
                    np.testing.assert_allclose(P @ pq, pq, atol=1e-14)


# ---------------------------------------------------------------------------
# 8. Isometry theorem: inter-site entropy is encoding-independent
# ---------------------------------------------------------------------------

class TestIsometryTheorem3Q(unittest.TestCase):
    def test_inter_site_entropy_encoding_independent(self):
        for N in [3, 4]:
            with self.subTest(N=N):
                psi = motzkin_spin2_psi(N)
                S_spin2 = entanglement_profile_spin2(psi, N)

                for enc in ALL_ENCODINGS_3Q:
                    pq = spin2_to_qubit_state_3q(psi, N, enc)
                    S_qubit = entanglement_profile_qubit_3q(pq, N)
                    inter_S = S_qubit[2::3][:N - 1]
                    np.testing.assert_allclose(
                        inter_S, S_spin2, atol=1e-10,
                        err_msg=f"enc={enc}, N={N}: inter-site mismatch"
                    )

    def test_intra_site_entropy_encoding_dependent(self):
        for N in [3, 4]:
            with self.subTest(N=N):
                psi = motzkin_spin2_psi(N)
                intra = {}
                for enc in ALL_ENCODINGS_3Q:
                    pq = spin2_to_qubit_state_3q(psi, N, enc)
                    S = entanglement_profile_qubit_3q(pq, N)
                    # first intra-site cut = S[0] (after 1st qubit of site 0)
                    intra[enc] = S[0]

                encs = list(intra)
                max_diff = max(
                    abs(intra[e1] - intra[e2])
                    for i, e1 in enumerate(encs) for e2 in encs[i + 1:]
                )
                self.assertGreater(max_diff, 1e-6,
                                   "All intra-site entropies are equal across encodings — unexpected")


# ---------------------------------------------------------------------------
# 9. entanglement_matrix_3q
# ---------------------------------------------------------------------------

class TestEntanglementMatrix3Q(unittest.TestCase):
    REQUIRED_KEYS = ["spin2_cuts", "S_spin2", "qubit_cuts", "S_qubit",
                     "inter_site_cuts", "intra_site_cuts"]

    def test_required_keys(self):
        for N in [3, 4]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_spin2_psi(N)
                    r = entanglement_matrix_3q(psi, N, enc)
                    for key in self.REQUIRED_KEYS:
                        self.assertIn(key, r)

    def test_array_lengths(self):
        for N in [3, 4]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_spin2_psi(N)
                    r = entanglement_matrix_3q(psi, N, enc)
                    self.assertEqual(len(r["S_spin2"]), N - 1)
                    self.assertEqual(len(r["S_qubit"]), 3 * N - 1)
                    self.assertEqual(len(r["spin2_cuts"]), N - 1)
                    self.assertEqual(len(r["qubit_cuts"]), 3 * N - 1)

    def test_inter_site_consistency(self):
        for N in [3, 4]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_spin2_psi(N)
                    r = entanglement_matrix_3q(psi, N, enc)
                    inter_S = r["S_qubit"][2::3][:N - 1]
                    np.testing.assert_allclose(inter_S, r["S_spin2"], atol=1e-10)

    def test_inter_intra_partition(self):
        for N in [3, 4]:
            for enc in ALL_ENCODINGS_3Q:
                with self.subTest(N=N, enc=enc):
                    psi = motzkin_spin2_psi(N)
                    r = entanglement_matrix_3q(psi, N, enc)
                    inter = set(r["inter_site_cuts"].tolist())
                    intra = set(r["intra_site_cuts"].tolist())
                    self.assertTrue(inter.isdisjoint(intra))
                    all_cuts = set(r["qubit_cuts"].tolist())
                    self.assertTrue(inter | intra <= all_cuts)


# ---------------------------------------------------------------------------
# 10. Gray-code adjacency
# ---------------------------------------------------------------------------

class TestGrayCodeAdjacency(unittest.TestCase):
    def test_consecutive_states_differ_by_one_bit(self):
        enc = ENCODINGS_3Q["gray_code"]
        consecutive = [(UP1, UP2), (UP2, FLAT), (FLAT, DOWN1), (DOWN1, DOWN2)]
        for s1, s2 in consecutive:
            with self.subTest(s1=s1, s2=s2):
                self.assertEqual(hamming3(enc[s1], enc[s2]), 1,
                                 f"Gray code: states {s1} and {s2} should differ by 1 bit")

    def test_up1_down2_differ_by_more_than_one_bit(self):
        enc = ENCODINGS_3Q["gray_code"]
        self.assertGreater(hamming3(enc[UP1], enc[DOWN2]), 1)

    def test_standard_binary_not_gray(self):
        enc = ENCODINGS_3Q["standard_binary"]
        # FLAT↔DOWN1 = 010↔011 differ by 1 bit, but DOWN1↔DOWN2 = 011↔100 differ by 3
        self.assertEqual(hamming3(enc[DOWN1], enc[DOWN2]), 3)


# ---------------------------------------------------------------------------
# 11. color_direction encoding structure
# ---------------------------------------------------------------------------

class TestColorDirectionStructure(unittest.TestCase):
    """The two high bits encode direction; the low bit encodes color."""
    def _dir_bits(self, v):
        return v >> 1   # bits [b2, b1]

    def _color_bit(self, v):
        return v & 1

    def test_flat_has_direction_00(self):
        enc = ENCODINGS_3Q["color_direction"]
        self.assertEqual(self._dir_bits(enc[FLAT]), 0b00)

    def test_ups_have_direction_01(self):
        enc = ENCODINGS_3Q["color_direction"]
        self.assertEqual(self._dir_bits(enc[UP1]), 0b01)
        self.assertEqual(self._dir_bits(enc[UP2]), 0b01)

    def test_downs_have_direction_10(self):
        enc = ENCODINGS_3Q["color_direction"]
        self.assertEqual(self._dir_bits(enc[DOWN1]), 0b10)
        self.assertEqual(self._dir_bits(enc[DOWN2]), 0b10)

    def test_color1_states_have_color_bit_0(self):
        enc = ENCODINGS_3Q["color_direction"]
        self.assertEqual(self._color_bit(enc[UP1]),   0)
        self.assertEqual(self._color_bit(enc[DOWN1]), 0)
        self.assertEqual(self._color_bit(enc[FLAT]),  0)

    def test_color2_states_have_color_bit_1(self):
        enc = ENCODINGS_3Q["color_direction"]
        self.assertEqual(self._color_bit(enc[UP2]),   1)
        self.assertEqual(self._color_bit(enc[DOWN2]), 1)


# ---------------------------------------------------------------------------
# 12. schwinger encoding structure
# ---------------------------------------------------------------------------

class TestSchwingerStructure(unittest.TestCase):
    def _up_bit(self, v):    return (v >> 0) & 1
    def _down_bit(self, v):  return (v >> 1) & 1
    def _color_bit(self, v): return (v >> 2) & 1

    def test_up_states_have_up_bit_set(self):
        enc = ENCODINGS_3Q["schwinger"]
        self.assertEqual(self._up_bit(enc[UP1]), 1)
        self.assertEqual(self._up_bit(enc[UP2]), 1)

    def test_down_states_have_down_bit_set(self):
        enc = ENCODINGS_3Q["schwinger"]
        self.assertEqual(self._down_bit(enc[DOWN1]), 1)
        self.assertEqual(self._down_bit(enc[DOWN2]), 1)

    def test_flat_has_neither_up_nor_down(self):
        enc = ENCODINGS_3Q["schwinger"]
        self.assertEqual(self._up_bit(enc[FLAT]),   0)
        self.assertEqual(self._down_bit(enc[FLAT]), 0)

    def test_color2_states_have_color_bit_set(self):
        enc = ENCODINGS_3Q["schwinger"]
        self.assertEqual(self._color_bit(enc[UP2]),   1)
        self.assertEqual(self._color_bit(enc[DOWN2]), 1)

    def test_color1_and_flat_have_color_bit_zero(self):
        enc = ENCODINGS_3Q["schwinger"]
        for state in [UP1, DOWN1, FLAT]:
            with self.subTest(state=state):
                self.assertEqual(self._color_bit(enc[state]), 0)

    def test_no_state_has_both_up_and_down_bits(self):
        enc = ENCODINGS_3Q["schwinger"]
        for state, code in enc.items():
            with self.subTest(state=state):
                self.assertFalse(
                    self._up_bit(code) == 1 and self._down_bit(code) == 1,
                    f"State {state} has both up and down bits set"
                )


# ---------------------------------------------------------------------------
# 13. One-hot encoding: single-site
# ---------------------------------------------------------------------------

class TestOneHotSingleSite(unittest.TestCase):
    def test_exactly_one_qubit_set_per_state(self):
        for spin in ALL_SPIN2_STATES:
            with self.subTest(spin=spin):
                code = ENCODING_ONE_HOT[spin]
                self.assertEqual(bin(code).count("1"), 1)

    def test_each_state_uses_distinct_qubit(self):
        codes = list(ENCODING_ONE_HOT.values())
        self.assertEqual(len(codes), len(set(codes)))

    def test_all_five_qubits_used(self):
        bits_used = set()
        for code in ENCODING_ONE_HOT.values():
            bits_used.add(code.bit_length() - 1)
        self.assertEqual(bits_used, {0, 1, 2, 3, 4})

    def test_single_site_embedding(self):
        for spin in ALL_SPIN2_STATES:
            with self.subTest(spin=spin):
                psi = np.zeros(D_SPIN2)
                psi[spin] = 1.0
                pq = spin2_to_qubit_state_onehot(psi, 1)
                self.assertEqual(pq.shape, (LOCAL_DIM_5Q,))
                expected = np.zeros(LOCAL_DIM_5Q)
                expected[ENCODING_ONE_HOT[spin]] = 1.0
                np.testing.assert_array_equal(pq, expected)


# ---------------------------------------------------------------------------
# 14. One-hot: round-trip and basic properties
# ---------------------------------------------------------------------------

class TestOneHotRoundTrip(unittest.TestCase):
    def test_output_shape(self):
        for N in [2, 3]:
            with self.subTest(N=N):
                psi = motzkin_spin2_psi(N)
                pq = spin2_to_qubit_state_onehot(psi, N)
                self.assertEqual(pq.shape, (LOCAL_DIM_5Q ** N,))

    def test_norm_preserved(self):
        for N in [2, 3]:
            with self.subTest(N=N):
                psi = motzkin_spin2_psi(N)
                pq = spin2_to_qubit_state_onehot(psi, N)
                np.testing.assert_allclose(np.linalg.norm(pq), 1.0, atol=1e-14)

    def test_round_trip(self):
        for N in [2, 3]:
            with self.subTest(N=N):
                psi = motzkin_spin2_psi(N)
                pq = spin2_to_qubit_state_onehot(psi, N)
                psi_rt = qubit_to_spin2_state_onehot(pq, N)
                np.testing.assert_allclose(psi_rt, psi, atol=1e-14)

    def test_exactly_5n_nonzero_for_full_support(self):
        for N in [2, 3]:
            with self.subTest(N=N):
                psi_full = np.ones(D_SPIN2 ** N) / np.sqrt(D_SPIN2 ** N)
                pq = spin2_to_qubit_state_onehot(psi_full, N)
                n_nonzero = int(np.sum(np.abs(pq) > 1e-14))
                self.assertEqual(n_nonzero, D_SPIN2 ** N)

    def test_complex_dtype_preserved(self):
        psi = motzkin_spin2_psi(2).astype(complex)
        psi[0] *= 1j
        pq = spin2_to_qubit_state_onehot(psi, 2)
        self.assertEqual(pq.dtype, complex)
        np.testing.assert_allclose(np.linalg.norm(pq), 1.0, atol=1e-14)


# ---------------------------------------------------------------------------
# 15. One-hot: raises on non-one-hot state
# ---------------------------------------------------------------------------

class TestOneHotRaisesOnInvalid(unittest.TestCase):
    def test_raises_on_zero_qubit_state(self):
        pq = np.zeros(LOCAL_DIM_5Q ** 2)
        pq[0] = 1.0   # all-zeros 5-qubit state at site 0 — not one-hot
        with self.assertRaisesRegex(ValueError, "one-hot|[Nn]on-one-hot"):
            qubit_to_spin2_state_onehot(pq, 2)

    def test_raises_on_multi_bit_state(self):
        pq = np.zeros(LOCAL_DIM_5Q ** 2)
        pq[3] = 1.0   # |00011⟩ — two bits set
        with self.assertRaisesRegex(ValueError, "one-hot|[Nn]on-one-hot"):
            qubit_to_spin2_state_onehot(pq, 2)


# ---------------------------------------------------------------------------
# 16. physical_subspace_mask_onehot
# ---------------------------------------------------------------------------

class TestPhysicalSubspaceMaskOnehot(unittest.TestCase):
    def test_size(self):
        for N in [1, 2, 3]:
            with self.subTest(N=N):
                mask = physical_subspace_mask_onehot(N)
                self.assertEqual(mask.shape, (D_SPIN2 ** N,))

    def test_no_duplicates(self):
        for N in [1, 2, 3]:
            with self.subTest(N=N):
                mask = physical_subspace_mask_onehot(N)
                self.assertEqual(len(mask), len(set(mask.tolist())))

    def test_all_codes_are_one_hot(self):
        valid_codes = set(ENCODING_ONE_HOT.values())
        for N in [1, 2, 3]:
            with self.subTest(N=N):
                for idx in physical_subspace_mask_onehot(N):
                    tmp = idx
                    for _ in range(N):
                        code = tmp % LOCAL_DIM_5Q
                        tmp //= LOCAL_DIM_5Q
                        self.assertIn(code, valid_codes,
                                      f"N={N}: mask index {idx} contains non-one-hot code {code:05b}")


# ---------------------------------------------------------------------------
# 17. physical_projector_onehot
# ---------------------------------------------------------------------------

class TestPhysicalProjectorOnehot(unittest.TestCase):
    def test_shape(self):
        for N in [1, 2]:
            with self.subTest(N=N):
                P = physical_projector_onehot(N)
                self.assertEqual(P.shape, (LOCAL_DIM_5Q ** N, LOCAL_DIM_5Q ** N))

    def test_idempotent(self):
        for N in [1, 2]:
            with self.subTest(N=N):
                P = physical_projector_onehot(N)
                np.testing.assert_allclose(P @ P, P, atol=1e-14)

    def test_trace_equals_5n(self):
        for N in [1, 2]:
            with self.subTest(N=N):
                P = physical_projector_onehot(N)
                np.testing.assert_allclose(np.trace(P), D_SPIN2 ** N, atol=1e-14)

    def test_projects_physical_state_to_itself(self):
        for N in [2]:
            with self.subTest(N=N):
                psi = motzkin_spin2_psi(N)
                pq = spin2_to_qubit_state_onehot(psi, N)
                P = physical_projector_onehot(N)
                np.testing.assert_allclose(P @ pq, pq, atol=1e-14)


# ---------------------------------------------------------------------------
# 18. Isometry theorem: one-hot inter-site entropy matches 3q result
# ---------------------------------------------------------------------------

class TestIsometryTheoremOnehot(unittest.TestCase):
    def test_inter_site_entropy_matches_spin2(self):
        for N in [3, 4]:
            with self.subTest(N=N):
                psi = motzkin_spin2_psi(N)
                S_spin2 = entanglement_profile_spin2(psi, N)

                pq_oh = spin2_to_qubit_state_onehot(psi, N)
                S_oh = entanglement_profile_qubit_onehot(pq_oh, N)
                inter_oh = S_oh[4::5][:N - 1]
                np.testing.assert_allclose(inter_oh, S_spin2, atol=1e-10)

    def test_inter_site_entropy_matches_3q(self):
        for N in [3, 4]:
            with self.subTest(N=N):
                psi = motzkin_spin2_psi(N)

                pq_3q = spin2_to_qubit_state_3q(psi, N, "gray_code")
                S_3q = entanglement_profile_qubit_3q(pq_3q, N)
                inter_3q = S_3q[2::3][:N - 1]

                pq_oh = spin2_to_qubit_state_onehot(psi, N)
                S_oh = entanglement_profile_qubit_onehot(pq_oh, N)
                inter_oh = S_oh[4::5][:N - 1]

                np.testing.assert_allclose(inter_oh, inter_3q, atol=1e-10)


# ---------------------------------------------------------------------------
# 19. entanglement_matrix_onehot
# ---------------------------------------------------------------------------

class TestEntanglementMatrixOnehot(unittest.TestCase):
    REQUIRED_KEYS = ["spin2_cuts", "S_spin2", "qubit_cuts", "S_qubit",
                     "inter_site_cuts", "intra_site_cuts"]

    def test_required_keys(self):
        for N in [3, 4]:
            with self.subTest(N=N):
                psi = motzkin_spin2_psi(N)
                r = entanglement_matrix_onehot(psi, N)
                for key in self.REQUIRED_KEYS:
                    self.assertIn(key, r)

    def test_array_lengths(self):
        for N in [3, 4]:
            with self.subTest(N=N):
                psi = motzkin_spin2_psi(N)
                r = entanglement_matrix_onehot(psi, N)
                self.assertEqual(len(r["S_spin2"]), N - 1)
                self.assertEqual(len(r["S_qubit"]), 5 * N - 1)
                self.assertEqual(len(r["spin2_cuts"]), N - 1)
                self.assertEqual(len(r["qubit_cuts"]), 5 * N - 1)

    def test_inter_site_consistency(self):
        for N in [3, 4]:
            with self.subTest(N=N):
                psi = motzkin_spin2_psi(N)
                r = entanglement_matrix_onehot(psi, N)
                inter_S = r["S_qubit"][4::5][:N - 1]
                np.testing.assert_allclose(inter_S, r["S_spin2"], atol=1e-10)

    def test_inter_intra_partition(self):
        for N in [3, 4]:
            with self.subTest(N=N):
                psi = motzkin_spin2_psi(N)
                r = entanglement_matrix_onehot(psi, N)
                inter = set(r["inter_site_cuts"].tolist())
                intra = set(r["intra_site_cuts"].tolist())
                self.assertTrue(inter.isdisjoint(intra))
                all_cuts = set(r["qubit_cuts"].tolist())
                self.assertTrue(inter | intra <= all_cuts)


if __name__ == "__main__":
    unittest.main()
