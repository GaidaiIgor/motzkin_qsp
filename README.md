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

### Motzkin states

`get_motzkin_circuit` builds a circuit that prepares the exact 2-colored Motzkin state for a chosen optimization target (`"qubits"`, `"cx"`, or `"depth"`):

```python
from spin_chain_state_prep.preparation import get_motzkin_circuit

circuit = get_motzkin_circuit(num_sites=8, optimization_target="cx")
print(circuit.num_qubits)
```

#### Optimization targets

Let $N$ be the number of sites. All three implementations use $3N$ data qubits and have
$O(N^2)$ transpiled CX count and circuit depth. The qubit target is ancilla-free, while
the CX and depth targets add a binary height counter of $\lfloor \log_2 \lfloor N/2 \rfloor \rfloor + 1$ ancilla qubits (the bit-length of the largest height $\lfloor N/2 \rfloor$). The CX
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

### Fredkin states

`get_fredkin_circuit` builds a circuit that prepares the exact 2-colored Fredkin (Dyck) state for an even
number of sites, using the same optimization targets as the Motzkin builder (`"qubits"`, `"cx"`, and `"depth"`):

```python
from spin_chain_state_prep.preparation import get_fredkin_circuit

circuit = get_fredkin_circuit(num_sites=8, optimization_target="cx")
```

#### Optimization targets

All targets use $2N$ data qubits (rather than the Motzkin $3N$). Unlike Motzkin, Fredkin's CX- and
depth-optimized constructions **coincide**: because a Dyck walk takes a step at every site, its
merged-reversal color stack (built from unconditional swaps) and its prefix multiplexor are
simultaneously CX- and depth-minimal, so `"cx"` and `"depth"` resolve to the same implementation and
produce identical circuits (both names are kept for symmetry with the Motzkin API).

Their resource scaling splits sharply, however:

- The `"cx"`/`"depth"` target adds a binary height counter of $\lfloor \log_2 (N/2) \rfloor + 1$ ancilla
  qubits — the bit-length of the largest height $N/2$ — for $2N + \lfloor \log_2 (N/2) \rfloor + 1$ qubits
  total, and has $O(N^2)$ transpiled CX count and circuit depth.
- The `"qubits"` target is ancilla-free ($2N$ qubits) but its transpiled CX count and depth grow
  **exponentially**, $O(2^{N/2})$: it reads the height out of the packed stack with a multiplexor over
  $\sim N/2$ stack qubits, and the idle-qubit "borrow-room" reduction that keeps this polynomial for
  Motzkin does not fit at two qubits per site. Going ancilla-free is therefore practical only for small $N$.

The transpiled resource measurements for $N = 2, 4, \ldots, 20$ make the split visible — the ancilla-free
curve rapidly outgrows the counter-based one:

![Transpiled CX count for the Fredkin optimization targets](plots/out/fredkin_opt_qubits_cx_cx.png)

![Transpiled circuit depth for the Fredkin optimization targets](plots/out/fredkin_opt_qubits_cx_depth.png)

## Layout

```
├── notebooks/                          # state-preparation guides
├── examples/
│   ├── prepare_fredkin_state.py        # resource report for the exact Fredkin circuits
│   └── prepare_motzkin_state.py        # resource report for the exact Motzkin circuits
├── plots/
│   ├── plots.py                        # plots transpiled Motzkin and Fredkin circuit resources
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
