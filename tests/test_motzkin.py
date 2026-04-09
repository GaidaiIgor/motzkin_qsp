"""
Tests for the Motzkin spin chain Hamiltonian and ground state (src/motzkin.py).

Test categories
---------------
1. Hamiltonian structure  – Hermiticity, shape, sparsity, positive semi-definiteness
2. Analytical ground state – correct N=2 and N=3 states from the paper (Eq. 1)
3. Numerical ground state  – exact diagonalization via quimb, energy ≈ 0
4. Agreement numerical vs analytical – overlap = 1 for N = 2..6
5. Motzkin path properties – paths never go below 0, end at 0, enumeration counts
6. Ground-state support   – all computational-basis states in the ground state
                            are valid Motzkin paths (for N = 2..6)
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
import scipy.sparse as sp

from motzkin import (
    UP, FLAT, DOWN,
    motzkin_hamiltonian,
    motzkin_ground_state,
    analytical_motzkin_state,
    enumerate_motzkin_paths,
    is_valid_motzkin_path,
    motzkin_number,
    state_to_paths,
    _two_site_projector,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fidelity(psi1: np.ndarray, psi2: np.ndarray) -> float:
    """Return |⟨ψ1|ψ2⟩|²."""
    return abs(np.dot(psi1.conj(), psi2)) ** 2


def basis_index(path, d=3) -> int:
    """Convert a path tuple to a computational-basis index."""
    N = len(path)
    return sum(path[i] * d ** (N - 1 - i) for i in range(N))


# ---------------------------------------------------------------------------
# 1. Hamiltonian structure
# ---------------------------------------------------------------------------

class TestHamiltonianStructure:
    @pytest.mark.parametrize("N", [2, 3, 4, 5])
    def test_shape(self, N):
        H = motzkin_hamiltonian(N)
        assert H.shape == (3 ** N, 3 ** N)

    @pytest.mark.parametrize("N", [2, 3, 4, 5])
    def test_hermitian(self, N):
        H = motzkin_hamiltonian(N)
        diff = (H - H.T).toarray()
        np.testing.assert_allclose(diff, 0, atol=1e-12)

    @pytest.mark.parametrize("N", [2, 3, 4, 5])
    def test_positive_semidefinite(self, N):
        """All eigenvalues should be ≥ 0 (H is a sum of projectors)."""
        H = motzkin_hamiltonian(N)
        evals = np.linalg.eigvalsh(H.toarray())
        assert np.all(evals >= -1e-10), f"Negative eigenvalue found: {evals.min():.3e}"

    @pytest.mark.parametrize("N", [2, 3, 4])
    def test_ground_energy_is_zero(self, N):
        """The Motzkin Hamiltonian is frustration-free; the ground energy must be 0."""
        H = motzkin_hamiltonian(N)
        evals = np.linalg.eigvalsh(H.toarray())
        assert abs(evals[0]) < 1e-10, f"Ground energy = {evals[0]:.3e}, expected 0"

    def test_n1_raises(self):
        with pytest.raises(ValueError):
            motzkin_hamiltonian(1)

    @pytest.mark.parametrize("N", [2, 3, 4, 5])
    def test_sparse_format(self, N):
        H = motzkin_hamiltonian(N)
        assert sp.issparse(H), "Hamiltonian should be a sparse matrix"


class TestTwoSiteProjector:
    def test_projector_hermitian(self):
        Pi = _two_site_projector()
        np.testing.assert_allclose(Pi, Pi.T, atol=1e-14)

    def test_projector_psd(self):
        Pi = _two_site_projector()
        evals = np.linalg.eigvalsh(Pi)
        assert np.all(evals >= -1e-12)

    def test_projector_shape(self):
        Pi = _two_site_projector()
        assert Pi.shape == (9, 9)

    def test_projector_annihilates_valid_pairs(self):
        """
        Pi should annihilate the two-site components of the ground state,
        i.e., the valid nearest-neighbour pairs found in Motzkin paths.

        The five valid two-site combinations that cannot be 'fixed' by Pi
        and that appear in Motzkin paths are:
          |↑↓⟩, |↑0⟩ (height remains ≥ 0 locally), |0↑⟩, |00⟩, |0↓⟩

        Actually, the KERNEL of Pi_{i,i+1} spans states where the local
        two-site configuration does NOT violate the Motzkin constraint.
        The ground-state projector has eigenvalue 0 on the Motzkin subspace.

        We verify this by checking Pi|↑↓⟩ + Pi|00⟩ = 0 (the N=2 ground state).
        """
        d = 3
        Pi = _two_site_projector()

        # N=2 ground state: (|↑↓⟩ + |00⟩)/√2
        v = np.zeros(9)
        v[UP * d + DOWN] = 1.0  # |↑↓⟩
        v[FLAT * d + FLAT] = 1.0  # |00⟩
        v /= np.sqrt(2)

        result = Pi @ v
        np.testing.assert_allclose(result, 0, atol=1e-14)


# ---------------------------------------------------------------------------
# 2. Analytical ground state
# ---------------------------------------------------------------------------

class TestAnalyticalGroundState:
    def test_n2_state(self):
        """
        N=2: |ψ⟩ = (1/√2)(|↑↓⟩ + |00⟩)   [paper, after Eq. 1]
        """
        psi = analytical_motzkin_state(2)
        d = 3
        expected = np.zeros(d ** 2)
        expected[UP * d + DOWN] = 1.0   # |↑↓⟩
        expected[FLAT * d + FLAT] = 1.0  # |00⟩
        expected /= np.sqrt(2)
        np.testing.assert_allclose(psi, expected, atol=1e-14)

    def test_n3_state(self):
        """
        N=3: |ψ⟩ = (1/2)(|↑↓0⟩ + |↑0↓⟩ + |0↑↓⟩ + |000⟩)  [paper, after Eq. 1]
        """
        psi = analytical_motzkin_state(3)
        d = 3
        expected = np.zeros(d ** 3)
        for path in [(UP, DOWN, FLAT), (UP, FLAT, DOWN), (FLAT, UP, DOWN), (FLAT, FLAT, FLAT)]:
            expected[basis_index(path)] = 1.0
        expected /= np.sqrt(4)
        np.testing.assert_allclose(psi, expected, atol=1e-14)

    @pytest.mark.parametrize("N", [2, 3, 4, 5])
    def test_normalised(self, N):
        psi = analytical_motzkin_state(N)
        np.testing.assert_allclose(np.linalg.norm(psi), 1.0, atol=1e-14)

    @pytest.mark.parametrize("N", [2, 3, 4])
    def test_zero_energy(self, N):
        """⟨ψ|H|ψ⟩ = 0 for the analytical Motzkin state."""
        H = motzkin_hamiltonian(N)
        psi = analytical_motzkin_state(N)
        energy = float(psi @ (H @ psi))
        assert abs(energy) < 1e-12, f"Energy = {energy:.3e} for N={N}"

    @pytest.mark.parametrize("N", [2, 3, 4, 5, 6])
    def test_equal_amplitudes(self, N):
        """All non-zero amplitudes in the Motzkin state must be equal."""
        psi = analytical_motzkin_state(N)
        nonzero = psi[np.abs(psi) > 1e-12]
        np.testing.assert_allclose(nonzero, nonzero[0], atol=1e-13)

    @pytest.mark.parametrize("N", [2, 3, 4, 5])
    def test_support_equals_motzkin_paths(self, N):
        """The number of non-zero amplitudes equals the Motzkin number M(N)."""
        psi = analytical_motzkin_state(N)
        n_nonzero = int(np.sum(np.abs(psi) > 1e-12))
        assert n_nonzero == motzkin_number(N)


# ---------------------------------------------------------------------------
# 3. Numerical ground state (quimb Lanczos)
# ---------------------------------------------------------------------------

class TestNumericalGroundState:
    @pytest.mark.parametrize("N", [2, 3, 4, 5])
    def test_energy_near_zero(self, N):
        energy, _ = motzkin_ground_state(N)
        assert abs(energy) < 1e-10, f"Ground energy = {energy:.3e} for N={N}"

    @pytest.mark.parametrize("N", [2, 3, 4, 5])
    def test_state_normalised(self, N):
        _, psi = motzkin_ground_state(N)
        np.testing.assert_allclose(np.linalg.norm(psi), 1.0, atol=1e-12)

    @pytest.mark.parametrize("N", [2, 3, 4])
    def test_is_eigenstate(self, N):
        """H|ψ⟩ = 0 up to numerical tolerance."""
        H = motzkin_hamiltonian(N)
        _, psi = motzkin_ground_state(N)
        residual = np.linalg.norm(H @ psi)
        assert residual < 1e-10, f"||H|ψ⟩|| = {residual:.3e} for N={N}"


# ---------------------------------------------------------------------------
# 4. Agreement: numerical vs analytical
# ---------------------------------------------------------------------------

class TestNumericalVsAnalytical:
    @pytest.mark.parametrize("N", [2, 3, 4, 5, 6])
    def test_fidelity_unity(self, N):
        """Exact Lanczos result must match the analytical Motzkin state."""
        _, psi_num = motzkin_ground_state(N)
        psi_anal = analytical_motzkin_state(N)
        f = fidelity(psi_num, psi_anal)
        assert abs(f - 1.0) < 1e-10, f"Fidelity = {f:.10f} for N={N}"


# ---------------------------------------------------------------------------
# 5. Motzkin path properties
# ---------------------------------------------------------------------------

class TestMotzkinPathProperties:
    def test_path_never_goes_below_zero(self):
        """Any valid Motzkin path must stay at height ≥ 0 at every step."""
        for N in [2, 3, 4, 5]:
            for path in enumerate_motzkin_paths(N):
                height = 0
                for step in path:
                    height += {UP: 1, FLAT: 0, DOWN: -1}[step]
                    assert height >= 0, f"Path {path} goes below 0"

    def test_path_ends_at_zero(self):
        """All valid Motzkin paths end at height 0."""
        for N in [2, 3, 4, 5]:
            for path in enumerate_motzkin_paths(N):
                total = sum({UP: 1, FLAT: 0, DOWN: -1}[s] for s in path)
                assert total == 0, f"Path {path} ends at height {total}"

    def test_invalid_path_below_zero(self):
        assert not is_valid_motzkin_path((DOWN, UP))          # goes to -1 first
        assert not is_valid_motzkin_path((DOWN, FLAT, UP))    # also invalid

    def test_invalid_path_nonzero_end(self):
        assert not is_valid_motzkin_path((UP, FLAT))           # ends at +1
        assert not is_valid_motzkin_path((UP, UP, DOWN))       # ends at +1

    def test_valid_paths_trivial(self):
        assert is_valid_motzkin_path((UP, DOWN))
        assert is_valid_motzkin_path((FLAT,))
        assert is_valid_motzkin_path((FLAT, FLAT))
        assert is_valid_motzkin_path((UP, FLAT, DOWN))
        assert is_valid_motzkin_path((UP, UP, DOWN, DOWN))

    def test_motzkin_numbers(self):
        """
        Known Motzkin numbers: M(1)=1, M(2)=2, M(3)=4, M(4)=9, M(5)=21, M(6)=51.
        OEIS A001006.
        """
        known = {1: 1, 2: 2, 3: 4, 4: 9, 5: 21, 6: 51}
        for N, expected in known.items():
            assert motzkin_number(N) == expected, (
                f"Motzkin number M({N}) = {motzkin_number(N)}, expected {expected}"
            )


# ---------------------------------------------------------------------------
# 6. Ground-state support: all basis states are valid Motzkin paths
# ---------------------------------------------------------------------------

class TestGroundStateSupportIsMotzkin:
    @pytest.mark.parametrize("N", [2, 3, 4, 5, 6])
    def test_numerical_gs_only_on_valid_paths(self, N):
        """
        The numerical ground state must have support only on valid Motzkin paths.
        This verifies the Motzkin path 'no-go-below-zero' constraint for the
        exact ground state found by Lanczos diagonalization.
        """
        _, psi = motzkin_ground_state(N)
        for amp, path in state_to_paths(psi, N, tol=1e-8):
            assert is_valid_motzkin_path(path), (
                f"N={N}: path {path} has amplitude {amp:.4f} but is not a valid Motzkin path"
            )

    @pytest.mark.parametrize("N", [2, 3, 4, 5, 6])
    def test_analytical_gs_only_on_valid_paths(self, N):
        """Same check for the analytically constructed ground state."""
        psi = analytical_motzkin_state(N)
        for amp, path in state_to_paths(psi, N, tol=1e-8):
            assert is_valid_motzkin_path(path), (
                f"N={N}: path {path} with amplitude {amp:.4f} is not a valid Motzkin path"
            )

    @pytest.mark.parametrize("N", [2, 3, 4, 5, 6])
    def test_invalid_paths_have_zero_amplitude(self, N):
        """
        Computational-basis states that are NOT valid Motzkin paths must have
        zero amplitude in the ground state.
        """
        psi = analytical_motzkin_state(N)
        d = 3
        from itertools import product as iproduct
        for raw_path in iproduct([UP, FLAT, DOWN], repeat=N):
            idx = basis_index(raw_path)
            if not is_valid_motzkin_path(raw_path):
                assert abs(psi[idx]) < 1e-14, (
                    f"N={N}: invalid path {raw_path} has non-zero amplitude {psi[idx]:.3e}"
                )