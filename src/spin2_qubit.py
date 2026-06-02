"""
Canonical mappings from spin-2 (d=5) states to qubit states.

Each spin-2 site has a 5-dimensional local Hilbert space
{|UP1⟩, |UP2⟩, |FLAT⟩, |DOWN1⟩, |DOWN2⟩}
(colored Motzkin steps: UP/DOWN with color c ∈ {1,2}, and a color-less FLAT step).

Two independent embedding strategies are provided, each in its own set of functions.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
3-qubit embedding   d=5 → 2³=8  (3 unphysical states per site)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Four encodings are offered via the ``encoding`` parameter:

1. ``'standard_binary'``
   Assigns the five spin-2 states their natural binary sequence.
   UP1→|000⟩, UP2→|001⟩, FLAT→|010⟩, DOWN1→|011⟩, DOWN2→|100⟩
   Unphysical: |101⟩, |110⟩, |111⟩

2. ``'gray_code'``
   Follows the 3-bit reflected Gray code so consecutive spin-2 states
   (in the order UP1→UP2→FLAT→DOWN1→DOWN2) differ by exactly one bit flip.
   UP1→|000⟩, UP2→|001⟩, FLAT→|011⟩, DOWN1→|010⟩, DOWN2→|110⟩
   Unphysical: |100⟩, |101⟩, |111⟩
   Hamming distances: UP1↔UP2=1, UP2↔FLAT=1, FLAT↔DOWN1=1, DOWN1↔DOWN2=1.

3. ``'color_direction'``
   Semantic encoding: the two high-order bits encode the *direction*
   (00=flat, 01=up, 10=down) and the low-order bit encodes the *color*
   (0=color 1, 1=color 2; irrelevant for FLAT).
   FLAT→|000⟩, UP1→|010⟩, UP2→|011⟩, DOWN1→|100⟩, DOWN2→|101⟩
   Unphysical: |001⟩, |110⟩, |111⟩
   Qubit 2 of each site is 0 for both FLAT and UP1/DOWN1 (color-1 steps).

4. ``'schwinger'``
   Three dedicated qubits: qubit 0 = "is up-step?", qubit 1 = "is down-step?",
   qubit 2 = "color 2?".  Analogous to the Schwinger-boson pair encoding for
   spin-1, extended with a color qubit.
   FLAT→|000⟩, UP1→|001⟩, DOWN1→|010⟩, UP2→|101⟩, DOWN2→|110⟩
   Unphysical: |011⟩ (both up and down), |100⟩ (color-2 flat), |111⟩
   The U(1) charge structure: Σ q0_i = N_up, Σ q1_i = N_down, and for
   valid Motzkin paths N_up = N_down; the color-2 qubit counts only colored steps.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
5-qubit one-hot embedding   d=5 → 2⁵=32  (27 unphysical states per site)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Each spin-2 basis state activates exactly one of five dedicated qubits:
   UP1→|00001⟩, UP2→|00010⟩, FLAT→|00100⟩, DOWN1→|01000⟩, DOWN2→|10000⟩
This is the most transparent representation: qubit j at each site is 1
iff the site is in spin-2 state j.  The five functions for this encoding
have the ``_onehot`` suffix and take no ``encoding`` parameter.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Isometry and entanglement
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
All 3-qubit encodings are local isometries  f : C⁵ → C⁸  (f†f = I₅).
Consequently *inter-site* entanglement entropies are encoding-independent.
Intra-site qubit cuts (positions not divisible by 3) are encoding-dependent,
and choosing the encoding with the lowest intra-site entropy is often
desirable for QSP/quantum circuit compilation.

The same isometry property holds for the one-hot embedding  f : C⁵ → C³²,
so inter-site entropies from the 5-qubit encoding also match those from any
3-qubit encoding.
"""

from __future__ import annotations

import numpy as np
import quimb as qu

# Local basis indices (same convention as motzkin_spin2.py)
UP1, UP2, FLAT, DOWN1, DOWN2 = 0, 1, 2, 3, 4
D_SPIN2 = 5  # spin-2 local Hilbert-space dimension

# ---------------------------------------------------------------------------
# 3-qubit encoding tables: spin-2 index (0–4) → 3-bit integer (0–7)
# ---------------------------------------------------------------------------

ENCODINGS_3Q: dict[str, dict[int, int]] = {
    "standard_binary": {
        UP1:   0b000,   # 0
        UP2:   0b001,   # 1
        FLAT:  0b010,   # 2
        DOWN1: 0b011,   # 3
        DOWN2: 0b100,   # 4
    },
    "gray_code": {
        # 3-bit reflected Gray code: 000, 001, 011, 010, 110
        UP1:   0b000,   # 0
        UP2:   0b001,   # 1
        FLAT:  0b011,   # 3
        DOWN1: 0b010,   # 2
        DOWN2: 0b110,   # 6
    },
    "color_direction": {
        # bits [b2,b1] = direction (00=flat, 01=up, 10=down), b0 = color (0=c1, 1=c2)
        FLAT:  0b000,   # 0
        UP1:   0b010,   # 2
        UP2:   0b011,   # 3
        DOWN1: 0b100,   # 4
        DOWN2: 0b101,   # 5
    },
    "schwinger": {
        # b0 = "is up?", b1 = "is down?", b2 = "color 2?"
        FLAT:  0b000,   # 0
        UP1:   0b001,   # 1
        DOWN1: 0b010,   # 2
        UP2:   0b101,   # 5
        DOWN2: 0b110,   # 6
    },
}

LOCAL_DIM_3Q = 8   # 2^3 per site
QUBITS_PER_SITE_3Q = 3

# ---------------------------------------------------------------------------
# 5-qubit one-hot encoding: spin-2 index → 5-bit integer (bit k set iff state == k)
# ---------------------------------------------------------------------------

ENCODING_ONE_HOT: dict[int, int] = {
    UP1:   0b00001,   # 1
    UP2:   0b00010,   # 2
    FLAT:  0b00100,   # 4
    DOWN1: 0b01000,   # 8
    DOWN2: 0b10000,   # 16
}

LOCAL_DIM_5Q = 32   # 2^5 per site
QUBITS_PER_SITE_5Q = 5


# ---------------------------------------------------------------------------
# 3-qubit helpers
# ---------------------------------------------------------------------------

def _get_enc_3q(encoding: str) -> dict[int, int]:
    if encoding not in ENCODINGS_3Q:
        raise ValueError(
            f"Unknown 3-qubit encoding '{encoding}'. "
            f"Available: {list(ENCODINGS_3Q)}"
        )
    return ENCODINGS_3Q[encoding]


def unphysical_states_3q(encoding: str) -> list[int]:
    """Return the three 3-bit indices (0–7) that are unphysical for this encoding."""
    enc = _get_enc_3q(encoding)
    return sorted(set(range(LOCAL_DIM_3Q)) - set(enc.values()))


# ---------------------------------------------------------------------------
# 3-qubit state conversion
# ---------------------------------------------------------------------------

def spin2_to_qubit_state_3q(
    psi: np.ndarray,
    N: int,
    encoding: str = "gray_code",
) -> np.ndarray:
    """
    Embed a spin-2 chain state into a 3-qubit-per-site qubit chain.

    Parameters
    ----------
    psi : array of shape (5^N,)
        State vector in the spin-2 computational basis, indexed as
        σ_0·5^{N-1} + σ_1·5^{N-2} + ⋯ + σ_{N-1}·5^0.
    N : int
        Chain length (number of spin-2 sites).
    encoding : str
        One of ``'standard_binary'``, ``'gray_code'``,
        ``'color_direction'``, ``'schwinger'``.

    Returns
    -------
    psi_qubit : array of shape (8^N,) = (2^{3N},)
        Exactly 5^N entries are non-zero.
    """
    assert psi.ndim == 1 and len(psi) == D_SPIN2 ** N, \
        f"Expected shape (5^N={D_SPIN2**N},), got {psi.shape}"
    enc = _get_enc_3q(encoding)

    psi_qubit = np.zeros(LOCAL_DIM_3Q ** N, dtype=psi.dtype)
    for spin2_idx, amp in enumerate(psi):
        if amp == 0:
            continue
        tmp = spin2_idx
        qubit_idx = 0
        for site in range(N):
            site_state = tmp % D_SPIN2
            tmp //= D_SPIN2
            qubit_idx += enc[site_state] * (LOCAL_DIM_3Q ** site)
        psi_qubit[qubit_idx] = amp

    return psi_qubit


def qubit_to_spin2_state_3q(
    psi_qubit: np.ndarray,
    N: int,
    encoding: str = "gray_code",
) -> np.ndarray:
    """
    Project a 3-qubit-per-site qubit chain state back onto the spin-2 subspace.

    Raises ``ValueError`` if any unphysical 3-qubit pattern carries non-negligible
    amplitude (threshold 1e-12).

    Parameters
    ----------
    psi_qubit : array of shape (8^N,)
    N : int
    encoding : str

    Returns
    -------
    psi : array of shape (5^N,)
    """
    assert len(psi_qubit) == LOCAL_DIM_3Q ** N
    enc = _get_enc_3q(encoding)
    inv_enc = {v: k for k, v in enc.items()}
    unphys = set(unphysical_states_3q(encoding))

    psi = np.zeros(D_SPIN2 ** N, dtype=psi_qubit.dtype)
    for qubit_idx, amp in enumerate(psi_qubit):
        if amp == 0:
            continue
        tmp = qubit_idx
        spin2_idx = 0
        valid = True
        for site in range(N):
            triple = tmp % LOCAL_DIM_3Q
            tmp //= LOCAL_DIM_3Q
            if triple in unphys:
                if abs(amp) > 1e-12:
                    raise ValueError(
                        f"Unphysical 3-qubit state |{triple:03b}⟩ at site {site} "
                        f"has amplitude {amp:.3e}."
                    )
                valid = False
                break
            spin2_idx += inv_enc[triple] * (D_SPIN2 ** site)
        if valid:
            psi[spin2_idx] = amp

    return psi


def physical_subspace_mask_3q(N: int, encoding: str = "gray_code") -> np.ndarray:
    """
    Return qubit-basis indices (in the 8^N space) that belong to the physical subspace.

    Shape: (5^N,) — one entry per spin-2 computational-basis state.
    """
    enc = _get_enc_3q(encoding)
    indices = np.empty(D_SPIN2 ** N, dtype=int)
    for spin2_idx in range(D_SPIN2 ** N):
        tmp = spin2_idx
        qubit_idx = 0
        for site in range(N):
            site_state = tmp % D_SPIN2
            tmp //= D_SPIN2
            qubit_idx += enc[site_state] * (LOCAL_DIM_3Q ** site)
        indices[spin2_idx] = qubit_idx
    return indices


def physical_projector_3q(N: int, encoding: str = "gray_code") -> np.ndarray:
    """
    Build the projector onto the physical (spin-2 image) subspace of the
    3N-qubit Hilbert space.

    Returns a dense (8^N × 8^N) matrix.  For large N prefer
    :func:`physical_subspace_mask_3q` instead.
    """
    mask = physical_subspace_mask_3q(N, encoding)
    dim = LOCAL_DIM_3Q ** N
    P = np.zeros((dim, dim), dtype=float)
    for i in mask:
        P[i, i] = 1.0
    return P


# ---------------------------------------------------------------------------
# 5-qubit (one-hot) state conversion
# ---------------------------------------------------------------------------

def spin2_to_qubit_state_onehot(
    psi: np.ndarray,
    N: int,
) -> np.ndarray:
    """
    Embed a spin-2 chain state using a 5-qubit one-hot encoding per site.

    Each spin-2 basis state |σ⟩ maps to the 5-qubit state with exactly one
    qubit in |1⟩:
        UP1→|00001⟩, UP2→|00010⟩, FLAT→|00100⟩, DOWN1→|01000⟩, DOWN2→|10000⟩

    Parameters
    ----------
    psi : array of shape (5^N,)
    N : int

    Returns
    -------
    psi_qubit : array of shape (32^N,) = (2^{5N},)
        Exactly 5^N entries are non-zero.
    """
    assert psi.ndim == 1 and len(psi) == D_SPIN2 ** N, \
        f"Expected shape (5^N={D_SPIN2**N},), got {psi.shape}"

    psi_qubit = np.zeros(LOCAL_DIM_5Q ** N, dtype=psi.dtype)
    for spin2_idx, amp in enumerate(psi):
        if amp == 0:
            continue
        tmp = spin2_idx
        qubit_idx = 0
        for site in range(N):
            site_state = tmp % D_SPIN2
            tmp //= D_SPIN2
            qubit_idx += ENCODING_ONE_HOT[site_state] * (LOCAL_DIM_5Q ** site)
        psi_qubit[qubit_idx] = amp

    return psi_qubit


def qubit_to_spin2_state_onehot(
    psi_qubit: np.ndarray,
    N: int,
) -> np.ndarray:
    """
    Project a 5-qubit-per-site (one-hot) qubit chain back onto the spin-2 subspace.

    Raises ``ValueError`` if any non-one-hot 5-qubit state has non-negligible
    amplitude (threshold 1e-12).

    Parameters
    ----------
    psi_qubit : array of shape (32^N,)
    N : int

    Returns
    -------
    psi : array of shape (5^N,)
    """
    assert len(psi_qubit) == LOCAL_DIM_5Q ** N
    inv_enc = {v: k for k, v in ENCODING_ONE_HOT.items()}
    valid_codes = set(ENCODING_ONE_HOT.values())

    psi = np.zeros(D_SPIN2 ** N, dtype=psi_qubit.dtype)
    for qubit_idx, amp in enumerate(psi_qubit):
        if amp == 0:
            continue
        tmp = qubit_idx
        spin2_idx = 0
        valid = True
        for site in range(N):
            code = tmp % LOCAL_DIM_5Q
            tmp //= LOCAL_DIM_5Q
            if code not in valid_codes:
                if abs(amp) > 1e-12:
                    raise ValueError(
                        f"Non-one-hot 5-qubit state |{code:05b}⟩ at site {site} "
                        f"has amplitude {amp:.3e}."
                    )
                valid = False
                break
            spin2_idx += inv_enc[code] * (D_SPIN2 ** site)
        if valid:
            psi[spin2_idx] = amp

    return psi


def physical_subspace_mask_onehot(N: int) -> np.ndarray:
    """
    Return qubit-basis indices (in the 32^N space) that belong to the physical subspace.

    Shape: (5^N,) — one entry per spin-2 computational-basis state.
    """
    indices = np.empty(D_SPIN2 ** N, dtype=int)
    for spin2_idx in range(D_SPIN2 ** N):
        tmp = spin2_idx
        qubit_idx = 0
        for site in range(N):
            site_state = tmp % D_SPIN2
            tmp //= D_SPIN2
            qubit_idx += ENCODING_ONE_HOT[site_state] * (LOCAL_DIM_5Q ** site)
        indices[spin2_idx] = qubit_idx
    return indices


def physical_projector_onehot(N: int) -> np.ndarray:
    """
    Build the projector onto the physical (spin-2 image) subspace of the
    5N-qubit Hilbert space.

    Returns a dense (32^N × 32^N) matrix.  For large N prefer
    :func:`physical_subspace_mask_onehot` instead.
    """
    mask = physical_subspace_mask_onehot(N)
    dim = LOCAL_DIM_5Q ** N
    P = np.zeros((dim, dim), dtype=float)
    for i in mask:
        P[i, i] = 1.0
    return P


# ---------------------------------------------------------------------------
# Entanglement entropy
# ---------------------------------------------------------------------------

def entanglement_profile_spin2(psi: np.ndarray, N: int) -> np.ndarray:
    """
    Von Neumann entanglement entropy for all N−1 inter-site cuts on the spin-2 chain.

    Parameters
    ----------
    psi : array of shape (5^N,)
    N   : int

    Returns
    -------
    S : array of shape (N−1,)
        S[k] = entropy at the cut between sites k and k+1 (k = 0, …, N−2).
    """
    dims = [D_SPIN2] * N
    return np.array(
        [float(qu.entropy_subsys(psi, dims, list(range(k + 1))))
         for k in range(N - 1)]
    )


def entanglement_profile_qubit_3q(
    psi_qubit: np.ndarray,
    N: int,
) -> np.ndarray:
    """
    Von Neumann entanglement entropy for all 3N−1 possible qubit cuts
    in the 3-qubit-per-site representation.

    Parameters
    ----------
    psi_qubit : array of shape (8^N,) = (2^{3N},)
    N : int

    Returns
    -------
    S : array of shape (3N−1,)
        S[j] = entropy of qubits 0..j (cut between qubit j and j+1, 0-indexed).
        Inter-site cuts (cuts after all 3 qubits of a site) are at S[2], S[5], …,
        i.e., ``S[2::3][:N-1]``.
    """
    dims = [2] * (3 * N)
    return np.array(
        [float(qu.entropy_subsys(psi_qubit, dims, list(range(j + 1))))
         for j in range(3 * N - 1)]
    )


def entanglement_profile_qubit_onehot(
    psi_qubit: np.ndarray,
    N: int,
) -> np.ndarray:
    """
    Von Neumann entanglement entropy for all 5N−1 possible qubit cuts
    in the 5-qubit one-hot representation.

    Parameters
    ----------
    psi_qubit : array of shape (32^N,) = (2^{5N},)
    N : int

    Returns
    -------
    S : array of shape (5N−1,)
        Inter-site cuts are at ``S[4::5][:N-1]``.
    """
    dims = [2] * (5 * N)
    return np.array(
        [float(qu.entropy_subsys(psi_qubit, dims, list(range(j + 1))))
         for j in range(5 * N - 1)]
    )


def entanglement_matrix_3q(
    psi: np.ndarray,
    N: int,
    encoding: str = "gray_code",
) -> dict:
    """
    Entanglement profiles for all cuts in both the spin-2 and 3-qubit representations.

    Parameters
    ----------
    psi : array of shape (5^N,)
    N   : int
    encoding : str

    Returns
    -------
    dict with keys:

    ``'spin2_cuts'``
        int array [1, 2, …, N−1] — cut positions in spin-2 units
    ``'S_spin2'``
        float array of shape (N−1,)
    ``'qubit_cuts'``
        int array [1, 2, …, 3N−1] — cut positions in qubit units
    ``'S_qubit'``
        float array of shape (3N−1,)
    ``'inter_site_cuts'``
        int array [3, 6, …, 3N−3] — qubit cut positions aligned with spin-2 cuts
    ``'intra_site_cuts'``
        int array of qubit cut positions *within* a site (not multiples of 3)
    """
    psi_qubit = spin2_to_qubit_state_3q(psi, N, encoding)
    S_spin2 = entanglement_profile_spin2(psi, N)
    S_qubit = entanglement_profile_qubit_3q(psi_qubit, N)

    inter = np.arange(3, 3 * N, 3)            # [3, 6, ..., 3N-3]
    all_cuts = np.arange(1, 3 * N)             # [1, ..., 3N-1]
    intra = np.setdiff1d(all_cuts, inter)

    return {
        "spin2_cuts": np.arange(1, N),
        "S_spin2": S_spin2,
        "qubit_cuts": all_cuts,
        "S_qubit": S_qubit,
        "inter_site_cuts": inter,
        "intra_site_cuts": intra[intra < 3 * N - 1],
    }


def entanglement_matrix_onehot(
    psi: np.ndarray,
    N: int,
) -> dict:
    """
    Entanglement profiles for all cuts in both the spin-2 and 5-qubit one-hot representations.

    Parameters
    ----------
    psi : array of shape (5^N,)
    N   : int

    Returns
    -------
    dict with keys:

    ``'spin2_cuts'``
        int array [1, 2, …, N−1]
    ``'S_spin2'``
        float array of shape (N−1,)
    ``'qubit_cuts'``
        int array [1, 2, …, 5N−1]
    ``'S_qubit'``
        float array of shape (5N−1,)
    ``'inter_site_cuts'``
        int array [5, 10, …, 5N−5]
    ``'intra_site_cuts'``
        int array of qubit cut positions within a site
    """
    psi_qubit = spin2_to_qubit_state_onehot(psi, N)
    S_spin2 = entanglement_profile_spin2(psi, N)
    S_qubit = entanglement_profile_qubit_onehot(psi_qubit, N)

    inter = np.arange(5, 5 * N, 5)
    all_cuts = np.arange(1, 5 * N)
    intra = np.setdiff1d(all_cuts, inter)

    return {
        "spin2_cuts": np.arange(1, N),
        "S_spin2": S_spin2,
        "qubit_cuts": all_cuts,
        "S_qubit": S_qubit,
        "inter_site_cuts": inter,
        "intra_site_cuts": intra[intra < 5 * N - 1],
    }
