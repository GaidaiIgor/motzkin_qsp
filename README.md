# Prepares Motzkin and Fredkin quantum states

Quantum state preparation for the ground states of Motzkin and Fredkin spin chains:
sequential circuit builders optimized for CX count, circuit depth, or qubit count.

## Installation

Requires Python 3.10 or newer.

```
pip install -e .
```

For the notebooks, install the plotting extra: ``pip install -e .[notebooks]``

## Layout

```
├── notebooks/                          # state-preparation guides
├── examples/
│   ├── prepare_fredkin_state.py        # resource report for the exact Fredkin circuits
│   └── prepare_motzkin_state.py        # resource report for the exact Motzkin circuits
├── src/
│   └── spin_chain_state_prep/
│       ├── common.py                   # machinery shared by the circuit builders
│       ├── opt_cx/                     # fewest CX: O(log N)-qubit height counter
│       │   ├── fredkin.py              # exact Fredkin state
│       │   └── motzkin.py              # exact Motzkin state
│       ├── opt_depth/                  # lowest depth: merged push/pop shift layers,
│       │   │                           #   pipelined counter updates, don't-care synthesis
│       │   └── motzkin.py              # exact Motzkin state, ~0.4x the depth of opt_cx
│       └── opt_qubits/                 # fewest qubits: exactly 3N data qubits, no ancillas
│           └── motzkin.py              # exact or height-capped Motzkin state; multiplexed
│                                       #   or linear-decoded rotations, whichever is cheaper
└── tests/                              # circuit and state-preparation tests
```

## Tests

```
python -m unittest discover
```
