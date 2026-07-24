# Prepares Motzkin and Fredkin quantum states

Quantum state preparation for the ground states of Motzkin and Fredkin spin chains:
sequential circuit builders optimized for CX count, circuit depth, or qubit count.

The Motzkin and Fredkin spin chains are one-dimensional models whose ground states are
uniform superpositions over balanced-parenthesis (Motzkin/Dyck-like) walks. They are of
interest because their local, translation-invariant Hamiltonians produce ground-state
entanglement that grows polynomially with system size, an unusual violation of the typical
area law that makes them valuable exactly-solvable test cases.

## Installation

Requires Python 3.10 or newer.

```
pip install -e .
```

For the notebook-only dependencies, install the optional extra: ``pip install -e .[notebooks]``

For the plotting utility, install its optional dependencies: ``pip install -e .[plots]``

## Usage

Build an exact 2-colored Motzkin state-preparation circuit by selecting an optimization target (the available targets are `"qubits"`, `"cx"`, and `"depth"`):

```python
from spin_chain_state_prep.preparation import get_motzkin_circuit

circuit = get_motzkin_circuit(num_sites=8, optimization_target="cx")
print(circuit.num_qubits)
```

### Optimization targets

Let $N$ be the number of sites. All three implementations use $3N$ data qubits and have
$O(N^2)$ transpiled CX count and circuit depth. The qubit target is ancilla-free, while
the CX and depth targets use $O(\log N)$ ancillas for a binary height counter. The CX
target has the smallest leading CX cost, while the depth target arranges more operations
into parallel layers to reduce depth. The transpiled resource measurements for
$N=1,\ldots,20$ show the finite-size constants:

![Transpiled CX count for all Motzkin optimization targets](plots/out/motzkin_opt_qubits_cx_depth_cx.png)

![Transpiled circuit depth for all Motzkin optimization targets](plots/out/motzkin_opt_qubits_cx_depth_depth.png)

The qubit-optimized implementation also supports height-capped preparation, which decreases
required state-preparation resources at the cost of fidelity. The fidelity is the ratio of
the number of valid words within the cap to the total number of valid words; it is not
generally linear in the difference between the exact maximum height and the cap.

```python
qubit_circuit = get_motzkin_circuit(num_sites=8, optimization_target="qubits", height_cap=2)
```

### Fredkin state preparation

Build an exact 2-colored Fredkin state-preparation circuit for an even number of sites:

```python
from spin_chain_state_prep.preparation import get_fredkin_circuit

circuit = get_fredkin_circuit(num_sites=8)
```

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
│       ├── common.py                   # reusable circuit-synthesis and gate primitives
│       └── preparation.py              # walk state-preparation hierarchy
└── tests/                              # circuit and state-preparation tests
```

## Tests

```
python -m unittest discover
```
