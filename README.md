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

For circuit generation alone: ``pip install -e .``

For the notebooks, plots, and tests as well: ``pip install -e ".[notebooks,plots,tests]"``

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
the CX and depth targets add a binary height counter of $\lfloor \log_2 \lfloor N/2 \rfloor \rfloor + 1$ ancilla qubits (the bit-length of the largest height $\lfloor N/2 \rfloor$, and none at all for $N = 1$, where the walk cannot leave height zero). The CX
target has the smallest leading CX cost, while the depth target arranges more operations
into parallel layers to reduce depth.

The qubit target reaches the same $O(N^2)$ scaling without a register of its own by *borrowing* that
counter: the sites that have not been prepared yet still hold zeros, and the counter needs only
$O(\log N)$ of them, so it lives in the idle band between the prepared sites and the color stack and
travels upward as that band moves. The band narrows as the walk runs out of sites, and the carry chain of
the counter's update is the first thing it can no longer hold, after which the counter steps without
carries. Two sites from the end the counter itself stops fitting, and hands over there: it writes the
height it holds into the stack as a *sentinel* — one set slot just above the packed colors, which is clean
whatever the height turns out to be — and is then cleared by XORing that same height back out of itself.
Only the sites past the handover carry the sentinel in their stack shifts; the ones before it shift the
colors alone, which is a slot less at every site.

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

Both targets have $O(N^2)$ transpiled CX count and circuit depth, and differ in what holds the height.
Because a Dyck walk steps at every site, its height has the parity of the site index, so both targets keep
only *half* the height in their counter — the dropped bit is the one the site index already tells. That
saves a qubit of register, a carry in its chain, and a step per site: from an even height an up step leaves
the half height alone while a down step decrements it, and from an odd height it is the other way round, so
one conditional step covers both directions where a full-height counter needs two.

- The `"cx"`/`"depth"` target adds a binary counter of $\lfloor \log_2 (N/4) \rfloor + 1$ ancilla qubits —
  the bit-length of half the largest height $N/2$ — for $2N + \lfloor \log_2 (N/4) \rfloor + 1$ qubits
  total.
- The `"qubits"` target is ancilla-free ($2N$ qubits) and *borrows* that same counter from the data qubits
  of the sites not yet prepared, as the Motzkin qubit target does. Two qubits per site instead of three
  make for a narrower idle band, so the counter is handed back with four sites left rather than one, and
  those four read their heights off the stack sentinel over windows of five slots at the widest. What going
  ancilla-free costs is then a constant factor: about $2\times$ the CX and $3.4\times$ the depth of the
  counter-based target at $N = 20$.

### Optimization target comparison

The transpiled resource measurements through 40 sites show the finite-size constants for both families. Colors identify optimization targets; circles denote Motzkin states and triangles denote Fredkin states, which use even site counts.

![Transpiled CX count for Motzkin and Fredkin optimization targets](plots/out/targets_cx.png)

![Transpiled circuit depth for Motzkin and Fredkin optimization targets](plots/out/targets_depth.png)

### Mirror states

The uncolored mirror preparations in `limbo.mirror` prepare a uniform nonnegative
left half and its reversed, sign-flipped right half. The default construction
prepares the midpoint height and generates the left half backward, consuming the
height register as it goes. At $N=40$ it improves both CX count and depth over SG,
using only data qubits. Choose `optimization_target="cx"` (the default) or
`"depth"`; set `sequential=True` to retain the original site-by-site preparation.

```python
from spin_chain_state_prep.limbo.mirror import get_mirror_prep

circuit = get_mirror_prep("motzkin").prepare(32)
```

See [the candidate comparison at N=40](docs/mirror_search_n40.md) for measurements
and [the amplification alternative](docs/mirror_preparation.md) for the previously
implemented $O(N\log N)$ construction. The accepted overall infidelity is $10^{-10}$.

## Layout

```
├── notebooks/                          # state-preparation guides
├── examples/
│   ├── prepare_fredkin_state.py        # resource report for the exact Fredkin circuits
│   └── prepare_motzkin_state.py        # resource report for the exact Motzkin circuits
├── plots/
│   ├── plots.py                        # plots transpiled resources across the walk states and GHZ
│   ├── targets.py                      # plots transpiled resources across the optimization targets
│   └── out/                            # generated figures and the data behind them
├── src/
│   └── spin_chain_state_prep/
│       ├── common.py                   # reusable circuit-synthesis and gate primitives
│       └── preparation.py              # walk state-preparation hierarchy
└── tests/                              # circuit and state-preparation tests
```

## Tests

```
pytest
```
