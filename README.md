# Prepares Motzkin and Fredkin quantum states

Quantum state preparation for the ground states of Motzkin and Fredkin spin chains:
exact reference constructions, spin-to-qubit encodings, and sequential circuit builders.

## Installation

Requires Python 3.10 or newer.

```
pip install -e .
```

For the notebooks, install the plotting extra: ``pip install -e .[notebooks]``

## Layout

```
├── notebooks/                          # guides and analyses; src_principled_1_guide.ipynb explains the algorithm
├── examples/
│   ├── prepare_fredkin_state.py        # resource report for the exact Fredkin circuits
│   └── prepare_motzkin_state.py        # resource report for the exact Motzkin circuits
├── src/
│   └── spin_chain_state_prep/
│       ├── encodings/                  # spin-to-qubit encodings and entanglement diagnostics
│       │   ├── qutrit_qubit.py         # spin-1 chain <-> qubit pairs
│       │   └── spin2_qubit.py          # spin-2 chain <-> 3-qubit and one-hot encodings
│       ├── prep/                       # sequential state-preparation circuit builders
│       │   ├── common.py               # machinery shared by the circuit builders
│       │   ├── opt_cx/                 # fewest CX: O(log N)-qubit height counter
│       │   │   ├── fredkin.py          # exact Fredkin state
│       │   │   └── motzkin.py          # exact Motzkin state
│       │   ├── opt_depth/              # lowest depth: merged push/pop shift layers,
│       │   │   │                       #   pipelined counter updates, don't-care synthesis
│       │   │   └── motzkin.py          # exact Motzkin state, ~0.4x the depth of opt_cx
│       │   └── opt_qubits/             # fewest qubits: exactly 3N data qubits, no ancillas
│       │       └── motzkin.py          # exact or height-capped Motzkin state; multiplexed
│       │                               #   or linear-decoded rotations, whichever is cheaper
│       └── reference/                  # ground truth to verify circuits against, no circuits
│           ├── colored_motzkin.py      # analytical 2-colored Motzkin ground state
│           └── motzkin.py              # Motzkin Hamiltonian, Lanczos, analytical ground state
└── tests/                              # mirrors the package layout
```

## Tests

```
python -m unittest discover
```

(run from the repository root; the ``tests.encodings`` subpackage must be imported via the
``tests`` package to avoid colliding with the standard-library ``encodings`` module)
