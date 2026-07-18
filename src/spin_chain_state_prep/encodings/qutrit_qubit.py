"""
Canonical mappings from spin-1 (qutrit) states to spin-1/2 (qubit-pair) states.

Each spin-1 site has a 3-dimensional local Hilbert space {|↑⟩, |0⟩, |↓⟩}.
We embed it into 2 qubits (4-dimensional), leaving one 2-qubit state unoccupied.

Three encodings are provided
----------------------------

1. ``'standard_binary'``
   |↑⟩ → |00⟩, |0⟩ → |01⟩, |↓⟩ → |10⟩,  unphysical: |11⟩
   The most common encoding in quantum-computing literature for mapping spin-1
   systems to qubit hardware.  Bit values simply label the three levels in order.

2. ``'gray_code'``
   |↑⟩ → |00⟩, |0⟩ → |01⟩, |↓⟩ → |11⟩,  unphysical: |10⟩
   Adjacent spin-1 levels differ by a single bit flip (Hamming distance 1).
   Useful when implementing the Motzkin hopping terms (|↑0⟩↔|0↑⟩, etc.) as
   sequences of single-qubit rotations, since each local spin transition costs
   only one CNOT in the natural gate decomposition.

3. ``'pair'``   (recommended for Motzkin states)
   |↑⟩ → |10⟩, |0⟩ → |00⟩, |↓⟩ → |01⟩,  unphysical: |11⟩
   Also called the *Schwinger boson* or *occupation number* encoding.
   Qubit 1 of site i = "is site i an up-step?",
   qubit 2 of site i = "is site i a down-step?".
   This encoding is especially natural for Motzkin paths because:
     - U(1) symmetry is manifest: Σ_i q1_i = N_↑, Σ_i q2_i = N_↓, and for
       valid Motzkin paths N_↑ = N_↓, so the total "charge" of each qubit
       species is conserved and equal.
     - The path-height constraint (never below 0) is equivalent to a
       partial-sum condition on q1 and q2.
     - The unphysical state |11⟩ represents an impossible co-occurrence of
       an up-step and a down-step at the same site.

Key mathematical property
--------------------------
All three encodings are local isometries  f : C³ → C⁴  (f†f = I₃).
Consequently the entanglement entropy at any *inter-site* cut is
**encoding-independent**: the reduced density matrix of k spin-1 sites
transforms as ρ → (f^⊗k) ρ (f^⊗k)†, and since f^⊗k is an isometry its
singular values are all 1, leaving the eigenspectrum — and hence the
entropy — unchanged.  Encodings differ only at *intra-site* qubit cuts
(positions 2k−1 in the qubit chain).
"""

from __future__ import annotations

import numpy as np
import quimb as qu

# Local basis indices (same convention as motzkin.py)
UP, FLAT, DOWN = 0, 1, 2

# ---------------------------------------------------------------------------
# Encoding tables: qutrit index → 2-bit integer (0–3)
# ---------------------------------------------------------------------------

ENCODINGS: dict[str, dict[int, int]] = {
    "standard_binary": {UP: 0b00, FLAT: 0b01, DOWN: 0b10},
    "gray_code":       {UP: 0b00, FLAT: 0b01, DOWN: 0b11},
    "pair":            {UP: 0b10, FLAT: 0b00, DOWN: 0b01},
}

# Human-readable labels for the qubit pairs
ENCODING_LABELS: dict[str, dict[int, str]] = {
    name: {q: f"|{q >> 1}{q & 1}⟩" for q in enc.values()}
    for name, enc in ENCODINGS.items()
}


def _get_enc(encoding: str) -> dict[int, int]:
    if encoding not in ENCODINGS:
        raise ValueError(
            f"Unknown encoding '{encoding}'. Available: {list(ENCODINGS)}"
        )
    return ENCODINGS[encoding]


def unphysical_state(encoding: str) -> int:
    """Return the unphysical 2-qubit computational-basis index (0–3)."""
    enc = _get_enc(encoding)
    return (set(range(4)) - set(enc.values())).pop()


# ---------------------------------------------------------------------------
# State conversion
# ---------------------------------------------------------------------------

def qutrit_to_qubit_state(
    psi: np.ndarray,
    N: int,
    encoding: str = "pair",
) -> np.ndarray:
    """
    Embed a qutrit chain state into the larger qubit-chain Hilbert space.

    Parameters
    ----------
    psi : array of shape (3^N,)
        State vector in the spin-1 computational basis.
    N : int
        Chain length (number of spin-1 sites).
    encoding : str
        One of ``'standard_binary'``, ``'gray_code'``, ``'pair'``.

    Returns
    -------
    psi_qubit : array of shape (4^N,) = (2^{2N},)
        State vector in the 2-qubit-per-site basis.
        Exactly 3^N entries are non-zero (the physical subspace).
        The global phase convention matches the input.
    """
    assert psi.ndim == 1 and len(psi) == 3**N, \
        f"Expected shape (3^N={3**N},), got {psi.shape}"
    enc = _get_enc(encoding)

    psi_qubit = np.zeros(4**N, dtype=psi.dtype)
    for qutrit_idx, amp in enumerate(psi):
        if amp == 0:
            continue
        # Decode the qutrit multi-index, re-encode as qubit multi-index
        tmp = qutrit_idx
        qubit_idx = 0
        for site in range(N):
            site_qutrit = tmp % 3
            tmp //= 3
            qubit_pair = enc[site_qutrit]
            qubit_idx += qubit_pair * (4**site)
        psi_qubit[qubit_idx] = amp

    return psi_qubit


def qubit_to_qutrit_state(
    psi_qubit: np.ndarray,
    N: int,
    encoding: str = "pair",
) -> np.ndarray:
    """
    Project a qubit-chain state back onto the physical (qutrit) subspace.

    Amplitude on the unphysical 2-qubit state is discarded.
    Raises ``ValueError`` if the unphysical amplitude is non-negligible.

    Parameters
    ----------
    psi_qubit : array of shape (4^N,)
    N : int
    encoding : str

    Returns
    -------
    psi : array of shape (3^N,)
    """
    assert len(psi_qubit) == 4**N
    enc = _get_enc(encoding)
    inv_enc = {v: k for k, v in enc.items()}  # qubit_pair → qutrit
    unphys = unphysical_state(encoding)

    psi = np.zeros(3**N, dtype=psi_qubit.dtype)
    for qubit_idx, amp in enumerate(psi_qubit):
        if amp == 0:
            continue
        tmp = qubit_idx
        qutrit_idx = 0
        valid = True
        for site in range(N):
            qubit_pair = tmp % 4
            tmp //= 4
            if qubit_pair == unphys:
                if abs(amp) > 1e-12:
                    raise ValueError(
                        f"Unphysical 2-qubit state |{unphys:02b}⟩ at site {site} "
                        f"has amplitude {amp:.3e}."
                    )
                valid = False
                break
            qutrit_idx += inv_enc[qubit_pair] * (3**site)
        if valid:
            psi[qutrit_idx] = amp

    return psi


# ---------------------------------------------------------------------------
# Physical-subspace projector
# ---------------------------------------------------------------------------

def physical_projector(N: int, encoding: str = "pair") -> np.ndarray:
    """
    Build the projector onto the physical (qutrit-image) subspace of the
    2N-qubit Hilbert space.

    Returns a dense (4^N × 4^N) matrix.  For large N prefer
    :func:`physical_subspace_mask` instead.
    """
    mask = physical_subspace_mask(N, encoding)
    dim = 4**N
    P = np.zeros((dim, dim), dtype=float)
    for i in mask:
        P[i, i] = 1.0
    return P


def physical_subspace_mask(N: int, encoding: str = "pair") -> np.ndarray:
    """
    Return the array of qubit-basis indices that belong to the physical
    subspace (i.e., those that are images of qutrit basis states).

    Shape: (3^N,)
    """
    enc = _get_enc(encoding)
    indices = np.empty(3**N, dtype=int)
    for qutrit_idx in range(3**N):
        tmp = qutrit_idx
        qubit_idx = 0
        for site in range(N):
            site_qutrit = tmp % 3
            tmp //= 3
            qubit_idx += enc[site_qutrit] * (4**site)
        indices[qutrit_idx] = qubit_idx
    return indices


# ---------------------------------------------------------------------------
# Entanglement entropy
# ---------------------------------------------------------------------------

def entanglement_profile_qutrit(psi: np.ndarray, N: int) -> np.ndarray:
    """
    Compute the von Neumann entanglement entropy for all N−1 inter-site cuts
    on the spin-1 chain.

    Parameters
    ----------
    psi : array of shape (3^N,)
    N   : int

    Returns
    -------
    S : array of shape (N−1,)
        S[k] = entropy of the reduced density matrix of sites 0..k
        (cut between sites k and k+1, for k = 0..N−2).
    """
    dims = [3] * N
    return np.array(
        [float(qu.entropy_subsys(psi, dims, list(range(k + 1))))
         for k in range(N - 1)]
    )


def entanglement_profile_qubit(
    psi_qubit: np.ndarray,
    N: int,
) -> np.ndarray:
    """
    Compute the von Neumann entanglement entropy for all 2N−1 possible cuts
    on the qubit chain.

    Parameters
    ----------
    psi_qubit : array of shape (4^N,) = (2^{2N},)
    N : int

    Returns
    -------
    S : array of shape (2N−1,)
        S[j] = entropy of qubits 0..j (cut between qubit j and j+1).
    """
    dims = [2] * (2 * N)
    return np.array(
        [float(qu.entropy_subsys(psi_qubit, dims, list(range(j + 1))))
         for j in range(2 * N - 1)]
    )


def entanglement_matrix(
    psi: np.ndarray,
    N: int,
    encoding: str = "pair",
) -> dict:
    """
    Compute entanglement profiles for all cuts in both the qutrit and qubit
    representations.

    Returns a dict with keys:
        'qutrit_cuts'   : int array [1, 2, ..., N-1] (cut positions in spin-1 units)
        'S_qutrit'      : float array of shape (N-1,)
        'qubit_cuts'    : int array [1, 2, ..., 2N-1] (cut positions in qubit units)
        'S_qubit'       : float array of shape (2N-1,)
        'inter_site_cuts': int array of even qubit cut positions [2, 4, ..., 2N-2]
        'intra_site_cuts': int array of odd qubit cut positions [1, 3, ..., 2N-3]
    """
    psi_qubit = qutrit_to_qubit_state(psi, N, encoding)
    S_qutrit = entanglement_profile_qutrit(psi, N)
    S_qubit = entanglement_profile_qubit(psi_qubit, N)

    # Inter-site qubit cuts coincide with spin-1 cuts: cut at 2k (k=1..N-1)
    inter = np.arange(2, 2 * N, 2)  # [2, 4, ..., 2N-2]
    intra = np.arange(1, 2 * N, 2)  # [1, 3, ..., 2N-1] → but last is 2N-1 (edge)

    return {
        "qutrit_cuts": np.arange(1, N),
        "S_qutrit": S_qutrit,
        "qubit_cuts": np.arange(1, 2 * N),
        "S_qubit": S_qubit,
        "inter_site_cuts": inter,
        "intra_site_cuts": intra[intra < 2 * N - 1],  # exclude boundary
    }
