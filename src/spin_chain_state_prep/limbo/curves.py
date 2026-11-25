"""Writes the curves of the walk-comparison figures out beside them, so that each picture keeps the numbers it is drawn
from and can be redrawn or read off without running the comparison again.

The two figures are drawn from tables of the same shape, a value per state per chain length, and both are written the
same way: a column per curve in the order the legend carries them, a row per chain length, and an empty cell wherever a
curve has no point at that length."""

import csv
from collections.abc import Iterable
from pathlib import Path

__all__ = ["write_curve_csv"]


def write_curve_csv(path: Path, site_counts: Iterable[int], curves: dict[str, dict[int, float]]):
    """Writes the curves of one figure as a table of a column per curve and a row per chain length.
    :param path: File the table is written to.
    :param site_counts: Chain lengths the rows run over.
    :param curves: Values of each curve by its legend label, each of them the values that curve carries by chain length.
        A length the curve has no point at is left out and comes out as an empty cell, which is how the states living on
        even chains alone are written on the rows of the odd ones."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["sites", *curves])
        writer.writerows([count, *(values.get(count, "") for values in curves.values())] for count in site_counts)
