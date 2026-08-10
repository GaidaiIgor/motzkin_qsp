# Changelog

## v0.5.0

- Removed height-capped Motzkin preparation: focus repo on exact state prep.

## v0.4.1

- Unified CX- and depth-optimized Motzkin branch rotations on the prefix multiplexor: asymptotically fewer CX and less depth; removed the don't-care path.
- Unified the height incrementer on `controlled_counter_step` and removed the clean-carry variant, which differed only at counter width 2.

## v0.4.0

- Added qubit-, CX-, and depth-optimized targets for exact 2-colored Fredkin state preparation, mirroring the Motzkin targets on 2N data qubits.
- `get_fredkin_circuit` now takes an `optimization_target` argument.

## v0.3.0

- Reduced code duplication between separate optimization modules by unifying them into a single template class hierarchy
- Improved depth of depth-optimized version

## v0.2.3

- Added plots comparing transpiled Motzkin-circuit resource counts across optimization targets.
- Reduced CX-optimized depth without changing CX count.

## v0.2.2

- Archived the reference constructions, spin-to-qubit encodings, their tests, and their analysis notebooks on the `archive` branch, then removed them from the main package.
- Flattened the package by moving `common`, `opt_cx`, `opt_depth`, and `opt_qubits` out of `prep` and updating their import paths.
- Removed the now-unused direct `scipy` and `quimb` requirements.

## v0.2.1

- Renamed `scripts/` to `examples/` and added `prepare_fredkin_state.py`, a Fredkin analog of the Motzkin resource-report example.

## v0.2.0

- Added exact ancilla-based preparation of the 2-colored Fredkin (Dyck) state on 2 qubits per site, reusing the Motzkin machinery.
- Restructured the repository into an installable src-layout package `spin_chain_state_prep` with functional subpackages: `reference` (Hamiltonians and analytical ground states, formerly `src/`), `encodings` (spin-to-qubit maps), and `prep` (circuit builders, formerly `src_principled_1/`).
- Split the circuit builders by optimization target: `prep/opt_cx` (`motzkin`, `fredkin`; fewest CX via an O(log N)-qubit height counter) and `prep/opt_qubits` (a single `motzkin` builder on exactly 3N qubits, unifying the formerly separate exact, height-capped, and linear-multiplexor variants), with shared machinery in `prep/common`.
- Merged the depth-optimized Motzkin preparation into `prep/opt_depth`: merged push/pop swap layers, a sentinel-free color stack, one conjugated carry-chain incrementer per site, and don't-care multiplexor synthesis cut circuit depth to ~0.4x of the CX-optimized builder.
- Replaced `requirements.txt` with `pyproject.toml`; imports no longer need `sys.path` manipulation.
- Removed the superseded `src_principled_0/` implementation (recoverable from git history if needed) and moved `prepare_motzkin_state.py` to `scripts/`.

## v0.1.5

- Replaced multi-controlled-X counter updates with rp_ccx carry chains into clean ancillas borrowed from the idle data tail.

## v0.1.4

- Replaced the recursive multiplexed-Ry decomposition with a Gray-code walk (at most 2^k CX) with zero-angle pruning, CX merging, and don't-care completion over unreachable heights.

## v0.1.3

- Replaced exact Fredkins and Toffolis with relative-phase versions (5 and 3 CX) wherever the phase-error input provably has zero amplitude on the prepared state.

## v0.1.2

- Removed the redundant stack sentinel bit; the stack register now holds only open-bracket colors and the last site costs 2 CX.

## v0.1.1

- Reduced CX count and depth for exact ancilla-based colored Motzkin preparation by using active height-counter widths in multiplexed rotations and controlled counter updates.
- Allowed exact circuit builders to handle valid odd-length Motzkin chains.

## v0.1.0

- Initial release with Motzkin state construction, spin-to-qubit encodings, tests, notebooks, and tensor-network, ancilla-free, and ancilla colored Motzkin preparation versions.
