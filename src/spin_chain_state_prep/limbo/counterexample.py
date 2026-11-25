"""Prepares the uniform state sum_h |u^h f^(m-h) d^h f^(m-h)> / sqrt(m+1) on N=2m sites.
Only the all-up prefix splits in the first half; its previous up qubit identifies that group. The second half
copies the first half's up flags into down flags in the same order. Each site is prepared once, preserving
the target's prefix probabilities with O(N) gates and depth, two qubits per site, and no ancillas."""
from math import asin, sqrt

from qiskit import QuantumCircuit

__all__ = ["OneColorMotzkinCounterexampleSGPrep"]


class OneColorMotzkinCounterexampleSGPrep:
    """Generates the height-sector counterexample sequentially in the uncolored Motzkin up/down encoding.
    Encodes flat as 00, up by setting the first site qubit, and down by setting the second. The all-up prefix
    at site j splits with up probability (m-j)/(m-j+1); every prefix containing a flat remains flat."""
    def prepare(self, num_sites: int) -> QuantumCircuit:
        """Builds the exact uniform superposition over h=0,...,m by splitting one group per first-half site.
        :param num_sites: Even number N=2m of sites in the chain.
        :return: Sequential preparation circuit using 2N qubits and no ancillary registers."""
        half = num_sites // 2
        circuit = QuantumCircuit(2 * num_sites)
        for site in range(half):
            angle = 2 * asin(sqrt((half - site) / (half - site + 1)))
            if site == 0:
                circuit.ry(angle, 2 * site)
            else:
                circuit.cry(angle, 2 * (site - 1), 2 * site)
        for site in range(half):
            circuit.cx(2 * site, 2 * (half + site) + 1)
        return circuit

    @staticmethod
    def target_indices(num_sites: int) -> list[int]:
        """Enumerates the counterexample words in the existing little-endian up/down encoding.
        :param num_sites: Even number N=2m of sites in the chain.
        :return: Basis indices of the m+1 equally weighted words, ordered by height h."""
        half = num_sites // 2
        return [sum((1 << (2 * site)) | (1 << (2 * (half + site) + 1)) for site in range(height)) for height in range(half + 1)]
