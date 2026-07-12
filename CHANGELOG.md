# Changelog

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
