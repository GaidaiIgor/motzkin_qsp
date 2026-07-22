# Prepares Motzkin and Fredkin quantum states

Quantum state preparation for the ground states of Motzkin and Fredkin spin chains:
sequential circuit builders optimized for CX count, circuit depth, or qubit count.

## Installation

Requires Python 3.10 or newer.

```
pip install -e .
```

For the notebook-only dependencies, install the optional extra: ``pip install -e .[notebooks]``

For the plotting utility, install its optional dependencies: ``pip install -e .[plots]``

## Layout

```
├── notebooks/                          # state-preparation guides
├── examples/
│   ├── prepare_fredkin_state.py        # resource report for the exact Fredkin circuits
│   └── prepare_motzkin_state.py        # resource report for the exact Motzkin circuits
├── plots/
│   ├── plots.py                        # plots transpiled Motzkin circuit resources
│   └── out/                            # generated plot images
├── src/
│   └── spin_chain_state_prep/
│       ├── common.py                   # machinery shared by the circuit builders
│       ├── opt_cx/                     # fewest CX: O(log N)-qubit height counter
│       │   ├── fredkin.py              # exact Fredkin state
│       │   └── motzkin.py              # exact Motzkin state
│       ├── opt_depth/                  # lowest depth via merged shifts and pipelined counter updates
│       │   └── motzkin.py              # exact Motzkin state with the lowest depth at large N
│       └── opt_qubits/                 # fewest qubits: exactly 3N data qubits, no ancillas
│           └── motzkin.py              # exact or capped state via multiplexed or linear rotations
└── tests/                              # circuit and state-preparation tests
```

## Tests

```
python -m unittest discover
```
