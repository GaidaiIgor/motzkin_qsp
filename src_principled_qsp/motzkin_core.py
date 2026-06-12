"""
motzkin_core.py
===============

Combinatorial / amplitude foundations for preparing the s-colored Motzkin spin
chain ground state ("colored Motzkin state").

Physics background
------------------
The colored Motzkin chain (Movassagh & Shor, PNAS 2016) is a 1D chain whose
local Hilbert space has dimension 2s+1.  For spin-2 we take s=2, so each site is
a 5-level system with basis states interpreted as walk *steps*:

    0  : flat               (height unchanged)
    +c : up   with color c  (height +1),  c in {0,...,s-1}
    -c : down with color c  (height -1)

A computational basis state of the whole chain is a sequence of n steps.  It is a
valid *s-colored Motzkin walk* iff

    (i)   the running height h_j = (#ups - #downs in the first j steps) is >= 0
          at every prefix and returns to h_n = 0 at the end  (a Motzkin path);
    (ii)  colors are matched in last-in-first-out (LIFO) order: each down step
          takes the color of the most recent still-unmatched up step.  (Think of
          ups as "(" of color c and downs as the matching ")"; the color of a
          ")" is forced by its partner "(".)

The frustration-free ground state is the *uniform* superposition over all such
colored walks:

        |psi> = (1/sqrt(N)) * sum_{valid colored walks w} |w>,

where N is the number of colored walks.  Every amplitude is identical; all the
physics lives in the *support* (which basis states are nonzero).

This module provides:
  * build_A          - suffix-count dynamic program (the "partition function"
                       used to derive sequential preparation angles),
  * enumerate_paths  - explicit enumeration of every colored walk (for n small),
  * seq_amplitude    - the amplitude a left-to-right (MPS) sequential preparation
                       assigns to a given walk; used to *prove numerically* that
                       the sequential construction yields the uniform state.

These are classical helpers (no quantum gates here); the actual circuits live in
motzkin_circuit.py / capped.py / motzkin_n8_circuit.py.
"""

import numpy as np
from itertools import product


def build_A(n, s=2):
    """
    Suffix counts for the (uncapped) s-colored Motzkin walk.

    Returns a dict A with

        A[(l, h)] = number of *colored* walk suffixes of length l that start at
                    height h and return to height 0, never going below 0.

    Recursion (one step peeled from the front of the suffix):

        A[(l, h)] = A[(l-1, h)]              # flat
                  + s * A[(l-1, h+1)]        # up in any of s colors
                  + A[(l-1, h-1)]  (h > 0)   # down (color forced -> no factor s)

    with base case A[(0, 0)] = 1.  Note the factor s multiplies the *up* term
    (the up step carries the free color choice); the down term has no factor
    because its color is fixed by LIFO matching.

    A[(n, 0)] is the total number of colored walks = the normalization N.
    These suffix counts are exactly the conditional "partition functions" that
    set the rotation angles for sequential preparation (see motzkin_circuit.angles).
    """
    A = {(0, 0): 1}
    for l in range(1, n + 1):
        for h in range(0, n + 1):
            val = (A.get((l - 1, h), 0)                       # flat
                   + s * A.get((l - 1, h + 1), 0)             # up (s colors)
                   + (A.get((l - 1, h - 1), 0) if h > 0 else 0))  # down (forced)
            if val:
                A[(l, h)] = val
    return A


def enumerate_paths(n, s=2):
    """
    Explicitly enumerate every s-colored Motzkin walk of length n.

    Each returned walk is a tuple of n steps in this encoding:

        'F'        : flat
        ('U', c)   : up   with color c in range(s)
        ('D', c)   : down with color c (c forced by LIFO matching)

    Strategy: first enumerate the bare *shapes* (sequences of F / U / D that form
    a valid Motzkin path), then for each shape assign the s free colors to the U
    steps and propagate them to the matching D steps through a stack (LIFO).

    Intended for small n (the count grows quickly; e.g. n=8 gives 1961 walks).
    Used to build exact target statevectors and to check uniformity of amplitudes.
    """
    # ---- (1) enumerate Motzkin shapes via depth-first search on the height ----
    shapes = []

    def rec(i, h, shape):
        if i == n:
            if h == 0:                 # must return to height 0
                shapes.append(tuple(shape))
            return
        rec(i + 1, h, shape + ['F'])           # flat
        rec(i + 1, h + 1, shape + ['U'])       # up
        if h > 0:                              # down only if above the floor
            rec(i + 1, h - 1, shape + ['D'])

    rec(0, 0, [])

    # ---- (2) color the ups freely; downs inherit the LIFO-matched up color ----
    colored = []
    for shape in shapes:
        ups = [j for j, st in enumerate(shape) if st == 'U']
        for colors in product(range(s), repeat=len(ups)):
            stack = []           # colors of currently-unmatched up steps (LIFO)
            full = []
            uidx = 0
            for st in shape:
                if st == 'F':
                    full.append('F')
                elif st == 'U':
                    c = colors[uidx]; uidx += 1
                    stack.append(c)               # push this up's color
                    full.append(('U', c))
                else:  # 'D'
                    c = stack.pop()               # forced: match most recent up
                    full.append(('D', c))
            colored.append(tuple(full))
    return colored


def seq_amplitude(path, A, n, s=2):
    """
    Amplitude that a left-to-right *sequential* (MPS-style) preparation assigns
    to one colored walk `path`, using the suffix counts A = build_A(n, s).

    At site i (remaining suffix length l = n - i) with current height h, the
    conditional probabilities of the three move types are

        p_flat = A[(l-1, h  )] / A[(l, h)]
        p_up   = A[(l-1, h+1)] / A[(l, h)]   (per color; the s colors share this)
        p_down = A[(l-1, h-1)] / A[(l, h)]

    A single chosen step contributes the square root of its conditional
    probability to the amplitude:
        - a flat step contributes sqrt(p_flat),
        - an up step of a *specific* color contributes sqrt(A[(l-1,h+1)]/A[(l,h)])
          (the rotation produces sqrt(s * A[(l-1,h+1)]/A[(l,h)]) split equally
          over s colors, so a specific color gets a 1/sqrt(s) share -> the value
          above),
        - a down step contributes sqrt(p_down).

    Multiplying these conditional sqrt-probabilities telescopes: the suffix
    counts cancel pairwise and every complete walk ends with amplitude exactly
    1/sqrt(A[(n,0)]) = 1/sqrt(N).  Computing this for all walks and checking they
    are equal is the numerical proof that the construction makes the uniform
    ground state.
    """
    h = 0
    amp = 1.0
    for i, st in enumerate(path):
        l = n - i
        denom = A[(l, h)]
        if st == 'F':
            amp *= np.sqrt(A.get((l - 1, h), 0) / denom)
        elif st[0] == 'U':
            amp *= np.sqrt(A.get((l - 1, h + 1), 0) / denom)  # one specific color
            h += 1
        else:  # 'D'
            amp *= np.sqrt(A.get((l - 1, h - 1), 0) / denom)
            h -= 1
    return amp


if __name__ == "__main__":
    # Self-check: for several n, confirm (a) enumeration count matches A[(n,0)],
    # and (b) the sequential construction assigns the *uniform* amplitude to
    # every colored walk (max deviation ~ machine epsilon) and is normalized.
    for n in [2, 4, 6, 8]:
        A = build_A(n)
        total = A[(n, 0)]
        paths = enumerate_paths(n)
        assert len(paths) == total, (n, len(paths), total)
        amps = np.array([seq_amplitude(p, A, n) for p in paths])
        uniform = 1 / np.sqrt(total)
        print(f"n={n}: #paths(colored,s=2)={total:6d}   physical dim 5^n={5**n:8d}   "
              f"max|amp-uniform|={np.max(np.abs(amps - uniform)):.2e}   "
              f"sum|amp|^2={np.sum(amps**2):.6f}")
