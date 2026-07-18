"""
Spin-2 (k=2 colors) colored Motzkin chain: analytical ground state.

The local Hilbert space has d=5 states, indexed as:
  UP1=0, UP2=1, FLAT=2, DOWN1=3, DOWN2=4

UP/DOWN c denotes a ±1 step with color c ∈ {1,2}; FLAT is the height-0 step.

The ground state is an equal-weight superposition of all valid colored Motzkin
paths.  A valid colored Motzkin path satisfies three constraints:
  1. Height non-negativity: cumulative height h(j) = #ups - #downs ≥ 0 for all j.
  2. Return to zero: h(N) = 0.
  3. Color matching: each d_c closes the most recent unmatched u_c of the *same*
     color — equivalently, the colored up/down steps form a properly nested
     sequence of colored parentheses (u_1,u_2,d_2,d_1 is valid;
     u_1,u_2,d_1,d_2 is not).

Reference: Movassagh & Shor, arXiv:1408.1657 (2016).
"""

from itertools import product as iproduct

import numpy as np

# Local basis indices
UP1 = 0    # up step, color 1  (height +1)
UP2 = 1    # up step, color 2  (height +1)
FLAT = 2   # flat step         (height  0)
DOWN1 = 3  # down step, color 1 (height -1)
DOWN2 = 4  # down step, color 2 (height -1)

D = 5  # local Hilbert-space dimension

# Color of each up/down basis state (None for FLAT)
STEP_COLOR = {UP1: 1, UP2: 2, FLAT: None, DOWN1: 1, DOWN2: 2}
IS_UP   = {UP1, UP2}
IS_DOWN = {DOWN1, DOWN2}


def is_valid_colored_motzkin_path(path) -> bool:
    """
    Return True if *path* is a valid colored Motzkin path.

    Validity requires all three constraints:
      1. Partial height h(j) ≥ 0 for every j  (enforced implicitly: popping
         an empty stack returns False).
      2. Total height = 0  (stack empty at end).
      3. Color matching: each down step closes the most recent unmatched up step
         of the *same* color (stack stores colors of unmatched up steps).

    Parameters
    ----------
    path : sequence of int
        Each element in {UP1, UP2, FLAT, DOWN1, DOWN2}.
    """
    stack = []  # colors of unmatched up-steps, innermost last
    for step in path:
        if step in IS_UP:
            stack.append(STEP_COLOR[step])
        elif step in IS_DOWN:
            if not stack or stack[-1] != STEP_COLOR[step]:
                return False
            stack.pop()
        # FLAT: no stack interaction
    return len(stack) == 0


def enumerate_colored_motzkin_paths(N: int) -> list:
    """Return all valid colored Motzkin paths of length N as a list of tuples."""
    return [p for p in iproduct(range(D), repeat=N)
            if is_valid_colored_motzkin_path(p)]


def analytical_motzkin_spin2_state(N: int) -> np.ndarray:
    """
    Construct the exact spin-2 colored Motzkin ground state as an equal
    superposition of all valid colored Motzkin paths.

    Parameters
    ----------
    N : int
        Chain length.

    Returns
    -------
    psi : numpy.ndarray, shape (5^N,)
        Normalised ground-state vector in the computational basis ordered as
        σ_1 * 5^{N-1} + σ_2 * 5^{N-2} + ... + σ_N * 5^0.
    """
    dim = D ** N
    psi = np.zeros(dim, dtype=float)

    for path in enumerate_colored_motzkin_paths(N):
        basis_idx = sum(path[i] * D ** (N - 1 - i) for i in range(N))
        psi[basis_idx] = 1.0

    psi /= np.linalg.norm(psi)
    return psi


def colored_motzkin_number(N: int) -> int:
    """Return the number of valid 2-colored Motzkin paths of length N."""
    return len(enumerate_colored_motzkin_paths(N))


def state_to_paths(psi: np.ndarray, N: int, tol: float = 1e-8):
    """
    Decompose a state vector into (amplitude, path) pairs for non-negligible
    amplitudes.

    Parameters
    ----------
    psi : array of shape (5^N,)
    N   : chain length
    tol : amplitude threshold

    Returns
    -------
    list of (amplitude, path_tuple) sorted by |amplitude| descending.
    """
    result = []
    for idx, amp in enumerate(psi):
        if abs(amp) > tol:
            path = []
            tmp = idx
            for _ in range(N):
                path.append(tmp % D)
                tmp //= D
            path = tuple(reversed(path))
            result.append((amp, path))
    result.sort(key=lambda x: -abs(x[0]))
    return result


def path_to_string(path) -> str:
    """Convert a colored Motzkin path tuple to a human-readable string."""
    symbols = {UP1: "u₁", UP2: "u₂", FLAT: "0", DOWN1: "d₁", DOWN2: "d₂"}
    return "|" + "".join(symbols[s] for s in path) + "⟩"