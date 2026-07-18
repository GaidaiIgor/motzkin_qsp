"""
Motzkin spin chain Hamiltonian and ground state via exact Lanczos diagonalization.

The Hamiltonian is defined in Eqs. (2)-(4) of arXiv:2603.23422:

    H = (1/2) * sum_{i=1}^{N-1} Pi_{i,i+1} + Pi_boundary

where the two-site projector is (Eq. 3):

    Pi_{i,i+1} = - (|↓0⟩⟨0↓| + |↑0⟩⟨0↑| + |↑↓⟩⟨00| + h.c.)   [circular]
                 + (|↑0⟩⟨↑0| + |0↑⟩⟨0↑| + |↓0⟩⟨↓0| + |0↓⟩⟨0↓| + |00⟩⟨00|)  [curly]
                 + |↑↓⟩⟨↑↓|                                       [square]

and the boundary term (Eq. 4):

    Pi_boundary = |↓⟩_1⟨↓|_1 + |↑⟩_N⟨↑|_N

Local spin-1 basis: |↑⟩ = 0, |0⟩ = 1, |↓⟩ = 2.
A Motzkin step maps to: ↑ → +1 (up), 0 → flat, ↓ → -1 (down).

The unique ground state (eigenvalue 0) is an equal superposition of all valid
Motzkin paths — paths that start and end at height 0 and never go below 0.
"""

from itertools import product as iproduct

import numpy as np
import quimb as qu
import scipy.sparse as sp

# Local basis indices
UP = 0
FLAT = 1
DOWN = 2

# Step heights for path height tracking
STEP_HEIGHT = {UP: +1, FLAT: 0, DOWN: -1}


# ---------------------------------------------------------------------------
# Hamiltonian construction
# ---------------------------------------------------------------------------

def _two_site_projector() -> np.ndarray:
    """
    Build the 9x9 two-site projector Pi_{i,i+1} as a dense numpy array.

    Two-site basis index convention: |a, b⟩ → a * 3 + b,
    with a, b ∈ {UP=0, FLAT=1, DOWN=2}.
    """
    d = 3
    Pi = np.zeros((d * d, d * d), dtype=float)

    def idx(a: int, b: int) -> int:
        return a * d + b

    # --- circular bracket: off-diagonal (hopping) terms ---
    # -|↓0⟩⟨0↓| - h.c.
    Pi[idx(DOWN, FLAT), idx(FLAT, DOWN)] = -1.0
    Pi[idx(FLAT, DOWN), idx(DOWN, FLAT)] = -1.0
    # -|↑0⟩⟨0↑| - h.c.
    Pi[idx(UP, FLAT), idx(FLAT, UP)] = -1.0
    Pi[idx(FLAT, UP), idx(UP, FLAT)] = -1.0
    # -|↑↓⟩⟨00| - h.c.
    Pi[idx(UP, DOWN), idx(FLAT, FLAT)] = -1.0
    Pi[idx(FLAT, FLAT), idx(UP, DOWN)] = -1.0

    # --- curly bracket: diagonal (energy penalty) terms ---
    for pair in [(UP, FLAT), (FLAT, UP), (DOWN, FLAT), (FLAT, DOWN), (FLAT, FLAT)]:
        Pi[idx(*pair), idx(*pair)] += 1.0

    # --- square bracket ---
    Pi[idx(UP, DOWN), idx(UP, DOWN)] += 1.0

    return Pi


def motzkin_hamiltonian(N: int) -> sp.csr_matrix:
    """
    Build the sparse Motzkin Hamiltonian for N spin-1 sites (Eqs. 2-4).

    Parameters
    ----------
    N : int
        Chain length (number of spin-1 sites, N >= 2).

    Returns
    -------
    H : scipy.sparse.csr_matrix, shape (3^N, 3^N)
        The Motzkin Hamiltonian in the computational basis.
    """
    if N < 2:
        raise ValueError("Chain length N must be at least 2.")

    d = 3
    dim = d ** N

    Pi_local = sp.csr_matrix(_two_site_projector())
    H = sp.csr_matrix((dim, dim), dtype=float)

    # Bulk: (1/2) * sum_{i=0}^{N-2}  I^{⊗i} ⊗ Pi ⊗ I^{⊗(N-2-i)}
    for i in range(N - 1):
        left = sp.eye(d ** i, format="csr")
        right = sp.eye(d ** (N - 2 - i), format="csr")
        op = sp.kron(sp.kron(left, Pi_local, format="csr"), right, format="csr")
        H = H + 0.5 * op

    # Boundary: |↓⟩_1⟨↓|_1  (penalise down-step at site 1)
    proj_down = sp.csr_matrix(([1.0], ([DOWN], [DOWN])), shape=(d, d))
    H = H + sp.kron(proj_down, sp.eye(d ** (N - 1), format="csr"), format="csr")

    # Boundary: |↑⟩_N⟨↑|_N  (penalise up-step at last site)
    proj_up = sp.csr_matrix(([1.0], ([UP], [UP])), shape=(d, d))
    H = H + sp.kron(sp.eye(d ** (N - 1), format="csr"), proj_up, format="csr")

    return H.tocsr()


# ---------------------------------------------------------------------------
# Ground state via quimb / Lanczos
# ---------------------------------------------------------------------------

def motzkin_ground_state(N: int):
    """
    Find the ground state of the Motzkin Hamiltonian using exact diagonalization
    (quimb wraps ARPACK's Lanczos for sparse matrices).

    Parameters
    ----------
    N : int
        Chain length.

    Returns
    -------
    energy : float
        Ground-state energy (should be 0 for the exact Motzkin model).
    psi : numpy.ndarray, shape (3^N,)
        Ground-state vector, normalised to 1.
    """
    H = motzkin_hamiltonian(N)
    # qu.eigh handles both dense and sparse; for sparse it uses ARPACK (Lanczos)
    energies, vecs = qu.eigh(H, k=1)
    energy = float(energies[0])
    psi = np.asarray(vecs[:, 0]).ravel()
    # Ensure positive global phase convention
    first_nonzero = psi[np.flatnonzero(np.abs(psi) > 1e-12)[0]]
    if first_nonzero < 0:
        psi = -psi
    return energy, psi


# ---------------------------------------------------------------------------
# Analytical ground state (equal superposition of Motzkin paths)
# ---------------------------------------------------------------------------

def is_valid_motzkin_path(path) -> bool:
    """
    Return True if *path* is a valid Motzkin path.

    A valid Motzkin path (length N):
      - starts at height 0,
      - ends at height 0,
      - never goes below the x-axis.

    Parameters
    ----------
    path : sequence of int
        Each element in {UP=0, FLAT=1, DOWN=2}.
    """
    height = 0
    for step in path:
        height += STEP_HEIGHT[step]
        if height < 0:
            return False
    return height == 0


def enumerate_motzkin_paths(N: int) -> list:
    """Return all valid Motzkin paths of length N as a list of tuples."""
    return [p for p in iproduct([UP, FLAT, DOWN], repeat=N)
            if is_valid_motzkin_path(p)]


def analytical_motzkin_state(N: int) -> np.ndarray:
    """
    Construct the exact Motzkin ground state as an equal superposition of
    all valid Motzkin paths.

    Parameters
    ----------
    N : int
        Chain length.

    Returns
    -------
    psi : numpy.ndarray, shape (3^N,)
        Normalised ground-state vector in the computational basis.
    """
    d = 3
    dim = d ** N
    psi = np.zeros(dim, dtype=float)

    for path in enumerate_motzkin_paths(N):
        # Basis index: σ_1 * d^{N-1} + σ_2 * d^{N-2} + ... + σ_N * d^0
        basis_idx = sum(path[i] * d ** (N - 1 - i) for i in range(N))
        psi[basis_idx] = 1.0

    psi /= np.linalg.norm(psi)
    return psi


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def state_to_paths(psi: np.ndarray, N: int, tol: float = 1e-8):
    """
    Decompose a state vector into (amplitude, path) pairs for non-negligible
    amplitudes.

    Parameters
    ----------
    psi : array of shape (3^N,)
    N   : chain length
    tol : amplitude threshold

    Returns
    -------
    list of (amplitude, path_tuple) sorted by |amplitude| descending.
    """
    d = 3
    result = []
    for idx, amp in enumerate(psi):
        if abs(amp) > tol:
            path = []
            tmp = idx
            for _ in range(N):
                path.append(tmp % d)
                tmp //= d
            path = tuple(reversed(path))
            result.append((amp, path))
    result.sort(key=lambda x: -abs(x[0]))
    return result


def path_to_string(path) -> str:
    """Convert a path tuple to a human-readable string."""
    symbols = {UP: "↑", FLAT: "0", DOWN: "↓"}
    return "|" + "".join(symbols[s] for s in path) + "⟩"


def motzkin_number(N: int) -> int:
    """Return the N-th Motzkin number (number of valid Motzkin paths of length N)."""
    return len(enumerate_motzkin_paths(N))