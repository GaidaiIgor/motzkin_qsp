"""Draws the preparation of the colorless 4-site Motzkin state, as circuits and as the walks those circuits carry.

The overview shows what the preparation does site by site, on a chain of any length N: every site but the last has its
step written by a rotation the height counter multiplexes, and then hands the counter that step to add. One zoom-in
follows for each box of the overview, drawn for the 4-site chain, opening its gates on the qubits it touches, with
barriers where the gate sequence changes what it is doing.
These are pictures to talk over rather than a transcript of the code: two of them are drawn as the simpler circuit the
site comes down to, the counter update of site 0 and the synthesis of the multiplexed rotations, which the docstrings
of plot_counter_update and plot_site_preparation say more about. Both still prepare the state the code prepares.
Alongside them goes the lattice path of every walk the preparation leaves with amplitude, the words of the finished
state and the prefixes standing after each site."""

import re
from itertools import accumulate
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import same_color
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.textpath import text_to_path
from matplotlib.transforms import Affine2D, Bbox, ScaledTranslation
from numpy import ndarray
from PIL import Image, ImageChops
from qiskit import QuantumCircuit, QuantumRegister

from spin_chain_state_prep.preparation import Layout
from spin_chain_state_prep.limbo.alt_prep import OneColorMotzkinDepthPrep, OneColorMotzkinLayout

NUM_SITES = 4
PREP_COLOR = "#9ecae1"
UPDATE_COLOR = "#f7c59f"
STACK_COLOR = "#d9c2e9"
FINAL_COLOR = "#c8c8c8"
GATE_COLOR = "#002d9c"
BARRIER_COLOR = "#cacaca"
WALK_COLORS = ("#1f5c99", "#d1495b")
FLAT_COLOR = "#8c8c8c"
ARROW_COLOR = "#d62728"
BOX_FONTSIZE = 14
# The margin every box leaves around its label, as a share of the size that label is set in.
BOX_MARGIN = 0.5
# The distance a brace keeps from its label, as a share of the size that label is set in.
BRACE_LABEL_GAP = 0.5
# The recursion figure carries little enough that its labels are set larger. Every box is fitted to the label it
# holds. The site figure holds more, and sizes the labels of its wires and of its gates apart.
RECURSION_FONT_SCALE = 1.4
SITE_LABEL_SCALE = 0.84
SITE_BOX_SCALE = 1.12
SLOT_WIDTH = 4
FIRST_COLUMN = 1.9
DRAW_SCALE = 0.7
DPI = 300
WIRE_FONTSIZE = 15
# Every site starts on the flat step, which its qubits encode as all zeros, and the counter starts and ends at zero.
SITE_KET, COUNTER_KET = r"$|f\rangle$", r"$|0\rangle$"
STEP_LETTERS = {1: "u", 0: "f", -1: "d"}
TREE_FONTSIZE = 15
TREE_UNPREPARED_COLOR = "#d62728"
# The distance the equals sign of a line keeps from the first term, as a share of the size the line is set in, which
# matches the blank mathtext leaves between the ket and the equals sign.
TREE_LABEL_GAP = 0.52
UP, DOWN, COUNTER = QuantumRegister(1, "up"), QuantumRegister(1, "down"), QuantumRegister(2, "h")
EXAMPLE_DIR = Path(__file__).resolve().parent / "out" / "example"

# One word of each colored family, as the step and the color of each site, a flat step carrying no color. Both
# nest a pair inside another and repeat a color, which is what the matching of the colors has to survive.
COLORED_WALKS = {"motzkin": [(1, 0), (1, 1), (-1, 1), (-1, 0), (0, None), (1, 0), (-1, 0), (0, None)],
                 "fredkin": [(1, 1), (-1, 1), (1, 0), (1, 1), (-1, 1), (-1, 0), (1, 0), (-1, 0)]}


def plot_overview():
    """Draws and saves the site-by-site skeleton of the preparation, on a chain of N sites, in abstract boxes.
    Sites 1, 2 and N-1 are drawn in full, each taking the rotation that writes its step and the counter update that
    follows it; site N-1 is the last site to take that pair. The sites between site 2 and it are left to an ellipsis,
    running the same pair of boxes over again. Site N stands apart because its step is forced and takes no rotation
    at all. The counter is H qubits wide, H being floor(log2(floor(N/2))) + 1, as much as the highest height of the
    chain needs, that height being half the length of it. Each stretch between two barriers is named under the circuit
    by the iteration it belongs to, site N being prepared by an iteration of its own."""
    figure, axes = plt.subplots(figsize=(17.4, 5.1))
    figure.subplots_adjust(0, 0, 1, 1)
    previous_y, last_y, counter_y = -3, -4, -5.4
    ellipsis_x = 2 * SLOT_WIDTH + FIRST_COLUMN
    previous_x = ellipsis_x + 2.2
    finalize_x = previous_x + 4.1
    wire_end = finalize_x + 1.4
    axes.set_xlim(-4.4, wire_end + 3)
    axes.set_ylim(counter_y - 1.15, 0.6)
    axes.set_aspect("equal")
    # The aspect only reaches the coordinates at drawing time, and the boxes and braces below measure text
    # against them before that, so it is applied here and they read one scale across and down rather than two.
    axes.apply_aspect()
    for wire_y, name, width, ket in ((0, "site 1", "2", SITE_KET), (-1, "site 2", "2", SITE_KET), (previous_y, "site $N-1$", "2", SITE_KET),
                                     (last_y, "site $N$", "2", SITE_KET), (counter_y, "height\ncounter", "$H$", COUNTER_KET)):
        axes.plot([0, ellipsis_x - 0.55], [wire_y, wire_y], color="black", linewidth=1.3, zorder=1)
        axes.plot([ellipsis_x + 0.55, wire_end], [wire_y, wire_y], color="black", linewidth=1.3, zorder=1)
        draw_dots(axes, [ellipsis_x - 0.28, ellipsis_x, ellipsis_x + 0.28], [wire_y] * 3)
        axes.text(-1.75, wire_y, name, ha="center", va="center", fontsize=WIRE_FONTSIZE)
        axes.text(-0.2, wire_y, ket, ha="right", va="center", fontsize=WIRE_FONTSIZE)
        axes.plot([0.38, 0.62], [wire_y - 0.13, wire_y + 0.13], color="black", linewidth=1.3)
        axes.text(0.62, wire_y + 0.2, width, ha="left", va="bottom", fontsize=WIRE_FONTSIZE)

    # The sites left out are drawn nowhere, so the gap their wires would run through carries dots of its own.
    for dots_x in (-1.45, ellipsis_x):
        draw_dots(axes, [dots_x] * 3, [-1.6, -2, -2.4])
    pairs = ((0, FIRST_COLUMN), (-1, SLOT_WIDTH + FIRST_COLUMN), (previous_y, previous_x))
    for index, (wire_y, prepare_x) in enumerate(pairs):
        # The boxes name no site, each of them standing on the wire of the site it belongs to.
        _, site_reach = draw_box(axes, prepare_x, wire_y, wire_y, "prepare\nsite", PREP_COLOR)
        # Site 1 stands at height zero for certain, so its rotation is a plain one with no counter to read.
        if index:
            draw_read(axes, prepare_x, wire_y - site_reach, counter_y)
        _, counter_reach = draw_box(axes, prepare_x + 2, counter_y, counter_y, "update\ncounter", UPDATE_COLOR)
        draw_read(axes, prepare_x + 2, counter_y + counter_reach, wire_y)
        draw_barrier(axes, prepare_x + 3)
    draw_barrier(axes, ellipsis_x + 0.9)
    # The forced last step reads the counter and empties it, so its box covers both wires instead of reading one of them.
    draw_box(axes, finalize_x, last_y, counter_y, "finalize", FINAL_COLOR)
    axes.text(wire_end + 0.2, counter_y, COUNTER_KET, ha="left", va="center", fontsize=WIRE_FONTSIZE)

    # The data qubits are gathered at both ends: they go in empty and come out holding the state of the whole chain.
    draw_brace(axes, -3.5, 0.35, last_y - 0.35, 0.9, "data qubits", WIRE_FONTSIZE, 90)
    draw_brace(axes, wire_end + 1.15, 0.35, last_y - 0.35, -0.9, r"$|M_N\rangle$", 17)
    # An iteration runs between two barriers, except that the first one starts with the wires and the last one, holding
    # the finalize box alone, ends with them.
    for left_x, right_x, name in ((0, FIRST_COLUMN + 3, "1"), (FIRST_COLUMN + 3, SLOT_WIDTH + FIRST_COLUMN + 3, "2"),
                                  (ellipsis_x + 0.9, previous_x + 3, "$N-1$"), (previous_x + 3, wire_end, "$N$")):
        axes.text((left_x + right_x) / 2, counter_y - 0.75, f"iteration {name}", ha="center", va="top", fontsize=WIRE_FONTSIZE)

    axes.axis("off")
    save_figure(figure, "circuits", "overview")


def draw_box(axes: Axes, x: float, top_y: float, bottom_y: float, label: str, color: str,
             fontsize: float = BOX_FONTSIZE) -> tuple[float, float]:
    """Draws one labelled unitary box, spanning the wires between the two given heights.
    The box is fitted to the label it holds on every side alike, leaving a margin of BOX_MARGIN of the size that label
    is set in above and below it as well as left and right, so that the boxes of every figure are padded the same way
    however large or small their text and however many lines it runs to. A box covering more than one wire is that
    much taller, the margin standing beyond the outermost wires it acts on. The label is measured on the axes it is
    drawn on, which must therefore already carry the limits and the aspect they keep.
    :param axes: Axes receiving the box.
    :param x: Horizontal center of the box.
    :param top_y: Height of the topmost wire the box acts on.
    :param bottom_y: Height of the bottommost wire the box acts on.
    :param label: Text written inside the box.
    :param color: Fill color of the box.
    :param fontsize: Size of the label text.
    :return: Width of the box, and how far it reaches past the wires it acts on, which is what the frames drawn around
        it and the connectors drawn to it are placed by."""
    text = axes.text(x, (top_y + bottom_y) / 2, label, ha="center", va="center", fontsize=fontsize, zorder=4)
    margin = BOX_MARGIN * fontsize * axes.get_figure().dpi / 72
    fitted = text.get_window_extent(axes.get_figure().canvas.get_renderer()).padded(margin).transformed(axes.transData.inverted())
    axes.add_patch(FancyBboxPatch((x - fitted.width / 2, bottom_y - fitted.height / 2), fitted.width, top_y - bottom_y + fitted.height,
                                  boxstyle="round,pad=0,rounding_size=0.1", facecolor=color, edgecolor="black", linewidth=1.3, zorder=3))
    return fitted.width, fitted.height / 2


def draw_barrier(axes: Axes, x: float):
    """Draws the barrier that separates one stretch of a circuit from the next, across every wire of the drawing.
    :param axes: Axes receiving the barrier.
    :param x: Horizontal position of the barrier."""
    axes.axvspan(x - 0.2, x + 0.2, color=BARRIER_COLOR, zorder=0)
    axes.plot([x, x], axes.get_ylim(), color="black", linewidth=1.6, linestyle=(0, (5, 4)), zorder=3)


def draw_stack_mark(axes: Axes, x: float, top_y: float, bottom_y: float, width: float):
    """Draws the picture of a stack of colors beside the wires that hold one, as filled slots under an arrow.
    The slots carry the two colors a step can take and the arrow points the way the stack grows, which is what marks
    these qubits as the ones lent to it without a word of text.
    :param axes: Axes receiving the picture.
    :param x: Horizontal center of the picture.
    :param top_y: Height the arrow reaches.
    :param bottom_y: Height the lowest slot stands on.
    :param width: Width of a slot."""
    slot_height = (top_y - bottom_y) / 6
    for slot in range(4):
        axes.add_patch(FancyBboxPatch((x - width / 2, bottom_y + slot * slot_height), width, slot_height,
                                      boxstyle="round,pad=0,rounding_size=0.04", facecolor=WALK_COLORS[slot % 2],
                                      edgecolor="black", linewidth=1.1, zorder=3))
    axes.arrow(x, bottom_y + 4.4 * slot_height, 0, 1.6 * slot_height, width=0.4 * width, head_width=width,
               head_length=0.9 * slot_height, length_includes_head=True, color="black")


def draw_read(axes: Axes, x: float, box_edge_y: float, read_y: float):
    """Draws the connector by which a box reads a register it leaves unchanged.
    :param axes: Axes receiving the connector.
    :param x: Horizontal position of the connector.
    :param box_edge_y: Height of the box edge the connector leaves from.
    :param read_y: Height of the wire being read."""
    axes.plot([x, x], [box_edge_y, read_y], color="black", linewidth=1.3, zorder=2)
    axes.plot([x], [read_y], marker="s", markersize=9, color="black", zorder=4)


def draw_dots(axes: Axes, xs: list[float], ys: list[float]):
    """Draws the dots of an ellipsis, standing for the wires or the columns a general chain has and this one omits.
    :param axes: Axes receiving the dots.
    :param xs: Horizontal positions of the dots.
    :param ys: Heights of the dots."""
    axes.plot(xs, ys, marker="o", markersize=3.5, linestyle="none", color="black", zorder=1)


def draw_brace(axes: Axes, x: float, top_y: float, bottom_y: float, width: float, label: str, fontsize: float,
               rotation: float = 0, horizontal: bool = False):
    """Draws a curly brace gathering the wires between two heights, its point turned to whichever side its width is,
    and writes the name of what it gathers beyond that point.
    The shape is the one a brace glyph has and neither a bracket nor an arc does: a straight arm over most of each
    half, a quarter turn hooking the end of that arm back out to the side, and a point in the middle where the two
    halves meet at an angle. Those are five pieces of curve and two straight runs, laid out from one end to the other.
    The label is anchored by the edge that faces the point rather than by its center, and stands BRACE_LABEL_GAP of
    its own size away from it, so that braces gathering names of any length or size are all lettered at one distance.
    A horizontal brace, gathering gates over the wires rather than wires beside them, is the same brace with its two
    coordinates exchanged, so every argument naming a horizontal position names a height for it and the other way round.
    :param axes: Axes receiving the brace.
    :param x: Horizontal position the brace is laid out from, the point standing a quarter of the width out from it.
    :param top_y: Height the upper end reaches.
    :param bottom_y: Height the lower end reaches.
    :param width: Signed distance from x out to the ends, negative for a brace pointing right.
    :param label: Name written beyond the point of the brace.
    :param fontsize: Size the label is set in.
    :param rotation: Angle the label is turned through, for a brace too tall to letter across.
    :param horizontal: Whether the brace lies along the wires, its coordinates exchanged as described above."""
    middle_y = (top_y + bottom_y) / 2
    # The arm sits halfway across, so a hook is a quarter turn of a circle of half the width. The point stands half of
    # that arm's reach out from it and runs a fraction of the turn's height, staying a point without sharpening to a cusp.
    spine_x, hook_reach, point_reach = x + 0.5 * width, 0.5 * abs(width), 0.1875 * abs(width)
    # A quarter turn of a circle is this much of its radius away from the corner, which is what rounds the hooks.
    control = 0.4477
    vertices = [(x + width, top_y), (x + 0.72 * width, top_y), (spine_x, top_y - control * hook_reach), (spine_x, top_y - hook_reach),
                (spine_x, middle_y + point_reach), (spine_x, middle_y + 0.45 * point_reach), (x + 0.34 * width, middle_y + 0.12 * point_reach),
                (x + 0.25 * width, middle_y), (x + 0.34 * width, middle_y - 0.12 * point_reach), (spine_x, middle_y - 0.45 * point_reach),
                (spine_x, middle_y - point_reach), (spine_x, bottom_y + hook_reach), (spine_x, bottom_y + control * hook_reach),
                (x + 0.72 * width, bottom_y), (x + width, bottom_y)]
    codes = [MplPath.MOVETO, *[MplPath.CURVE4] * 3, MplPath.LINETO, *[MplPath.CURVE4] * 6, MplPath.LINETO, *[MplPath.CURVE4] * 3]
    axes.add_patch(PathPatch(MplPath([vertex[::-1] for vertex in vertices] if horizontal else vertices, codes), facecolor="none",
                             edgecolor="black", linewidth=1.6))

    inverse = axes.transData.inverted()
    gap = BRACE_LABEL_GAP * fontsize * axes.get_figure().dpi / 72 * (inverse.transform((1, 0))[0] - inverse.transform((0, 0))[0])
    label_x = x + 0.25 * width + (-gap if width > 0 else gap)
    if horizontal:
        axes.text(middle_y, label_x, label, ha="center", va="top" if width > 0 else "bottom", multialignment="center", fontsize=fontsize,
                  rotation=rotation)
    else:
        axes.text(label_x, middle_y, label, ha="right" if width > 0 else "left", va="center", multialignment="center", fontsize=fontsize,
                  rotation=rotation)


def plot_overview_colored():
    """Draws and saves the site-by-site skeleton of the 2-colored preparation, on a chain of N sites, in abstract boxes.
    A colored site carries a color beside its step, which is the whole of what the colorless chain has no room for: the
    site spends three qubits rather than two, and the color an up step takes has to be kept until the down step that
    matches it arrives. The color stack is what keeps them, one slot per step still unmatched, and it keeps no register
    of its own: it is lent the last data qubits, counting back from the end of the chain, which belong to sites the
    preparation has not written yet and so still stand at zero. The picture of a stack beside those wires is what marks
    them. The lending is safe because the stack is widest while the walk is high, which is exactly while the end of the
    chain is furthest from being written, and it is empty by the time the turn of those sites comes. So a colored site
    takes three boxes where a colorless one takes two. Its steps are written first, exactly as they are without colors;
    then the counter; and last its color together with the stack, an up step drawing a fresh color and pushing it, a
    down step taking the color of the step it closes off the stack, that exchange being what makes the color update the
    one box standing on the borrowed qubits as well as on the site. The wires stand further apart here than in the
    colorless overview, the color update being the one operator that puts a box on two of them at once, which the
    ordinary spacing leaves no room to tell apart.
    Every label is set half again as large as the colorless overview sets it, so nothing is placed by hand: the columns
    are laid out from what the labels measure. Each box of a site takes a column of its own, a narrow gap past the one
    before it, so that the order the gates run in reads left to right even across boxes standing on different wires. The
    iterations are named under the circuit as in the colorless overview."""
    def measure(label: str, fontsize: float, margin: float = 0) -> Bbox:
        """Measures a label without leaving it drawn, padded on every side by a share of the size it is set in.
        :param label: Text to measure.
        :param fontsize: Size the text is set in.
        :param margin: Share of that size added on every side, BOX_MARGIN giving the width draw_box fits to.
        :return: Extent of the padded text in data units."""
        text = axes.text(0, 0, label, fontsize=fontsize)
        extent = text.get_window_extent(figure.canvas.get_renderer()).padded(margin * fontsize * figure.dpi / 72)
        text.remove()
        return extent.transformed(axes.transData.inverted())

    previous_y, last_y, counter_y = -5.25, -7, -9
    figure, axes = plt.subplots(figsize=(60, 8.6))
    figure.subplots_adjust(0, 0, 1, 1)
    label_size, box_size = 1.5 * WIRE_FONTSIZE, 1.5 * BOX_FONTSIZE
    # The axes runs far wider than anything drawn on it, so its height alone sets the scale, the same one the drawing had
    # at the smaller size, and the width is then laid out from what the labels measure at that scale.
    axes.set_xlim(-8, 70)
    axes.set_ylim(counter_y - 1.45, 1.05)
    axes.set_aspect("equal")
    # The aspect only reaches the coordinates at drawing time, and the boxes and braces below measure text
    # against them before that, so it is applied here and they read one scale across and down rather than two.
    axes.apply_aspect()

    prepare_width, counter_width, color_width, finalize_width = (measure(label, box_size, BOX_MARGIN).width for label in
                                                                 ("prepare\nsite", "update\ncounter", "update\ncolor", "finalize"))
    # A site runs from its preparation through its counter update to its color update, each box box_gap past the one before.
    box_gap, gap, ellipsis_width = 0.3, 0.8, 0.9
    site_width = prepare_width + counter_width + color_width + 2 * box_gap
    ellipsis_x = 1 + 2 * site_width + 2 * gap + ellipsis_width / 2
    site_lefts = (1, 1 + site_width + gap, ellipsis_x + ellipsis_width / 2 + gap)
    finalize_x = site_lefts[2] + site_width + gap + finalize_width / 2
    wire_end = finalize_x + finalize_width / 2 + 0.3
    barriers = sorted((*(left + site_width + gap / 2 for left in site_lefts), ellipsis_x + (ellipsis_width + gap) / 2))
    for barrier_x in barriers:
        draw_barrier(axes, barrier_x)

    for index, (wire_y, left) in enumerate(zip((0, -1.75, previous_y), site_lefts)):
        prepare_x = left + prepare_width / 2
        counter_x = prepare_x + (prepare_width + counter_width) / 2 + box_gap
        color_x = counter_x + (counter_width + color_width) / 2 + box_gap
        # The boxes name no site, each of them standing on the wire of the site it belongs to.
        _, site_reach = draw_box(axes, prepare_x, wire_y, wire_y, "prepare\nsite", PREP_COLOR, box_size)
        # Site 1 stands at height zero for certain, so its rotation is a plain one with no counter to read.
        if index:
            draw_read(axes, prepare_x, wire_y - site_reach, counter_y)
        _, counter_reach = draw_box(axes, counter_x, counter_y, counter_y, "update\ncounter", UPDATE_COLOR, box_size)
        draw_read(axes, counter_x, counter_y + counter_reach, wire_y)
        # The color update is one operator on two wires with others in between, so it is drawn as a box on each of them
        # and the line joining the two rather than as the one tall box that would cover the wires it leaves alone.
        axes.plot([color_x] * 2, [wire_y, last_y], color="black", linewidth=1.3, zorder=2)
        for box_y in (wire_y, last_y):
            draw_box(axes, color_x, box_y, box_y, "update\ncolor", STACK_COLOR, box_size)
    # The stack is empty by the last site, so the forced step reads the counter alone, as it does without colors.
    draw_box(axes, finalize_x, last_y, counter_y, "finalize", FINAL_COLOR, box_size)

    # Leftward from the wires come the starting states, the picture of the stack beside the qubits it is lent, the
    # names, and the brace gathering the data qubits, each set off from the next by the same narrow gap.
    stack_x = -0.3 - measure(SITE_KET, label_size).width - 0.15 - 0.225
    names_right = stack_x - 0.225 - 0.15
    names = ("site 1", "site 2", "site $N-1$", "site $N$", "height\ncounter")
    for wire_y, name, width, ket in zip((0, -1.75, previous_y, last_y, counter_y), names, ("3", "3", "3", "3", "$H$"), (*[SITE_KET] * 4, COUNTER_KET)):
        axes.plot([0, ellipsis_x - ellipsis_width / 2], [wire_y, wire_y], color="black", linewidth=1.3, zorder=1)
        axes.plot([ellipsis_x + ellipsis_width / 2, wire_end], [wire_y, wire_y], color="black", linewidth=1.3, zorder=1)
        draw_dots(axes, [ellipsis_x - 0.28, ellipsis_x, ellipsis_x + 0.28], [wire_y] * 3)
        axes.text(names_right, wire_y, name, ha="right", va="center", multialignment="center", fontsize=label_size)
        axes.text(-0.3, wire_y, ket, ha="right", va="center", fontsize=label_size)
        axes.plot([0.1, 0.34], [wire_y - 0.13, wire_y + 0.13], color="black", linewidth=1.3)
        axes.text(0.34, wire_y + 0.2, width, ha="left", va="bottom", fontsize=label_size)
    # The qubits the stack is lent are marked by a picture of one standing beside them rather than by a word.
    draw_stack_mark(axes, stack_x, previous_y + 0.35, last_y - 0.35, 0.45)

    # The sites left out are drawn nowhere, so the gap their wires would run through carries dots of its own.
    for dots_x in (names_right - measure("site 2", label_size).width / 2, ellipsis_x):
        draw_dots(axes, [dots_x] * 3, [-3.3, -3.5, -3.7])
    axes.text(wire_end + 0.15, counter_y, COUNTER_KET, ha="left", va="center", fontsize=label_size)

    # The data qubits are gathered at both ends: they go in empty and come out holding the state of the whole chain.
    brace_right = names_right - max(measure(name, label_size).width for name in names) - 0.15
    draw_brace(axes, brace_right - 0.7, 0.6, last_y - 0.6, 0.7, "data qubits", label_size, 90)
    draw_brace(axes, wire_end + 0.95, 0.6, last_y - 0.6, -0.7, r"$|M_N^{(2)}\rangle$", 1.5 * 17)
    # An iteration runs between two barriers, except that the first one starts with the wires and the last one, holding
    # the finalize box alone, runs on under the output label, its own being wider than that box.
    for left_x, right_x, name in ((0, barriers[0], "1"), (barriers[0], barriers[1], "2"), (barriers[2], barriers[3], "$N-1$"),
                                  (barriers[3], wire_end + 0.6, "$N$")):
        axes.text((left_x + right_x) / 2, counter_y - 0.9, f"iteration {name}", ha="center", va="top", fontsize=label_size)

    axes.axis("off")
    save_figure(figure, "circuits", "overview_colored")


def plot_site_preparation(site: int):
    """Draws and saves the rotations one site's step is written by, the up and the down step barrier separated.
    The angles are the preparation's own, but their synthesis is the plain recursion of apply_multiplexed_ry rather
    than the cheaper one the code picks, whose Gray-coded control pattern says nothing about what the rotation does.
    :param site: Index of the site whose rotations are drawn."""
    prep, layout, circuit = OneColorMotzkinDepthPrep(), get_layout(site), QuantumCircuit(UP, DOWN, COUNTER)
    counts, sites_left = prep.build_completion_counts(NUM_SITES), NUM_SITES - site
    heights = range(layout.get_max_height(NUM_SITES, site) + 1)
    up_angles = np.array([prep.up_step_angle(counts, sites_left, height) for height in heights])
    # The down step is written on the branch that did not step up, by halving its angles and letting the CX pair from
    # the up qubit negate the second half, which cancels the two wherever a step up has already been written.
    down_angles = np.array([prep.down_step_angle(counts, sites_left, height) for height in heights]) / 2
    up_qubit, down_qubit = layout.site_qubits[:2]
    apply_multiplexed_ry(circuit, up_angles, layout.height_qubits, up_qubit)
    cuts = []
    if down_angles.any():
        cuts = [len(circuit.data)]
        for _ in range(2):
            apply_multiplexed_ry(circuit, down_angles, layout.height_qubits, down_qubit)
            circuit.cx(up_qubit, down_qubit)
    save_circuit(circuit, cuts, f"{site}", f"prepare_site{site}")


def apply_multiplexed_ry(circuit: QuantumCircuit, angles: ndarray[float], controls: list[int], target: int):
    """Applies Ry(angles[height]) to a target for each height its little-endian control register can hold.
    The table is halved by its highest control: the two halves are written as their mean and their half difference,
    the mean applied unconditionally and the difference negated by a CX from that control, so that the two add on one
    of its values and cancel on the other. Each half then splits the same way until no control is left and a bare Ry
    remains. A table too short to fill both halves never sets its highest control, which therefore drops out.
    :param circuit: Circuit receiving the rotations.
    :param angles: Rotation angles for the heights the walk can reach, the rest being unreachable and left free.
    :param controls: Control qubits with the least-significant bit first.
    :param target: Qubit receiving each rotation."""
    if not controls:
        circuit.ry(angles[0], target)
        return
    half = 1 << (len(controls) - 1)
    if angles.size <= half:
        apply_multiplexed_ry(circuit, angles, controls[:-1], target)
        return
    low, high = angles[:half], np.pad(angles[half:], (0, 2 * half - angles.size))
    apply_multiplexed_ry(circuit, (low + high) / 2, controls[:-1], target)
    circuit.cx(controls[-1], target)
    apply_multiplexed_ry(circuit, (low - high) / 2, controls[:-1], target)
    circuit.cx(controls[-1], target)


def plot_site_schematic():
    """Draws and saves what the preparation of one site is made of, on a chain of any length.
    The step up is written by a rotation the height counter multiplexes: the counter says how far from zero the walk
    stands, and that is all the angle depends on. The step down is written by a rotation reading the up qubit as well,
    which is what leaves it written only on the branch that did not step up; a site never sets both of its qubits, and
    the pair left clear is the flat step. Only the low part of the counter is read, the walk being unable to have
    reached a height this early that the qubits above it would hold."""
    figure, axes = plt.subplots(figsize=(6.5, 3.1))
    figure.subplots_adjust(0, 0, 1, 1)
    label_size, wire_end = WIRE_FONTSIZE * SITE_LABEL_SCALE, 5.55
    axes.set_xlim(-2.8, wire_end + 0.4)
    axes.set_ylim(-3.6, 0.6)
    axes.set_aspect("equal")
    # The aspect only reaches the coordinates at drawing time, and the boxes and braces below measure text
    # against them before that, so it is applied here and they read one scale across and down rather than two.
    axes.apply_aspect()
    for wire_y, name, width in ((0, r"$\mathrm{up}_\ell$", None), (-1, r"$\mathrm{down}_\ell$", None), (-2, None, r"$a_{\ell-1}$"),
                                (-3, None, r"$H-a_{\ell-1}$")):
        axes.plot([0, wire_end], [wire_y, wire_y], color="black", linewidth=1.3, zorder=1)
        if name:
            axes.text(-0.1, wire_y, name, ha="right", va="center", fontsize=label_size)
        else:
            axes.plot([0.38, 0.62], [wire_y - 0.13, wire_y + 0.13], color="black", linewidth=1.3)
            axes.text(0.5, wire_y + 0.22, width, ha="center", va="bottom", fontsize=label_size)
    draw_brace(axes, -0.3, -1.95, -3.05, 0.23, "height\ncounter", label_size)

    box_size = BOX_FONTSIZE * SITE_BOX_SCALE
    _, up_reach = draw_box(axes, 1.55, 0, 0, "$R_y(A_u)$", PREP_COLOR, box_size)
    draw_read(axes, 1.55, -up_reach, -2)
    _, down_reach = draw_box(axes, 3.8, -1, -1, "$R_y(A_d)$", PREP_COLOR, box_size)
    draw_read(axes, 3.8, -1 + down_reach, 0)
    draw_read(axes, 3.8, -1 - down_reach, -2)

    axes.axis("off")
    save_figure(figure, "circuits", "prepare_site")


def draw_swap(axes: Axes, x: float, control_y: float | None, first_y: float, second_y: float):
    """Draws a swap of two qubits, optionally controlled on a third, with crosses and an optional control dot.
    :param axes: Axes receiving the gate.
    :param x: Horizontal position of the gate.
    :param control_y: Height of the controlling wire, or None for an uncontrolled swap.
    :param first_y: Height of one of the swapped wires.
    :param second_y: Height of the other swapped wire."""
    heights = (first_y, second_y) if control_y is None else (control_y, first_y, second_y)
    axes.plot([x, x], [min(heights), max(heights)], color=GATE_COLOR, linewidth=2, zorder=2)
    if control_y is not None:
        axes.plot([x], [control_y], marker="o", markersize=12, linestyle="none", color=GATE_COLOR, zorder=4)
    axes.plot([x] * 2, [first_y, second_y], marker="x", markersize=15, linestyle="none", color=GATE_COLOR,
              markeredgewidth=2.6, zorder=4)


def plot_color_schematic():
    """Draws and saves what the color preparation of one site is made of, on a chain of any length.
    A site that steps up takes a color of its own, drawn from nothing by a Hadamard its up qubit controls, so that the
    two colors come out of it equally and neither is preferred. A site that steps down takes no color of its own: it
    has to repeat the color of the up step it closes, which is the one waiting on top of the stack, and it takes that
    color by swapping it off the stack, which leaves the slot empty for the stack update that follows to close up. A
    flat site sets neither qubit and so leaves the stack alone. That is the whole of the operation: the two gates are
    controlled on different qubits of the same site, and no site ever fires both, a step being up or down and not
    both."""
    figure, axes = plt.subplots(figsize=(5.3, 3.1))
    figure.subplots_adjust(0, 0, 1, 1)
    label_size, wire_end = WIRE_FONTSIZE * SITE_LABEL_SCALE, 5.4
    axes.set_xlim(-1.3, wire_end + 0.4)
    axes.set_ylim(-3.6, 0.6)
    axes.set_aspect("equal")
    axes.apply_aspect()
    # Only the top of the stack takes part, so the slots below it are drawn nowhere.
    for wire_y, name in ((0, r"$\mathrm{up}_\ell$"), (-1, r"$\mathrm{down}_\ell$"), (-2, r"$\mathrm{color}_\ell$"), (-3, "$s_1$")):
        axes.plot([0, wire_end], [wire_y, wire_y], color="black", linewidth=1.3, zorder=1)
        axes.text(-0.1, wire_y, name, ha="right", va="center", fontsize=label_size)

    box_size = BOX_FONTSIZE * SITE_BOX_SCALE
    _, reach = draw_box(axes, 1.8, -2, -2, "$H$", PREP_COLOR, box_size)
    draw_control(axes, 1.8, -2 + reach, 0)
    draw_swap(axes, 3.9, -1, -2, -3)

    axes.axis("off")
    save_figure(figure, "circuits", "prepare_color")


def plot_color_update_cx_schematic():
    """Draws and saves the CX-optimized color update of one site, which MotzkinCXPrep emits, as a fresh color, a shift
    down and a color copy for an up step, and a color exchange and a shift up for a down step, on shared wires.
    Slot s_1 is drawn at the bottom and higher indices run upward to w_l, the larger of h_max(l - 1) and h_max(l), since
    the stack holds up to the first of these before the site and up to the second after it. The up branch draws the
    color of the site with a Hadamard, rotates the stack toward higher indices, bringing zero padding to s_1, then XORs
    the site color into that slot with a CX. The CX needs no control on the up qubit, since the color qubit of every
    site not stepping up is still clear there. The down branch swaps the color off s_1 into the site, leaving a zero
    there, and rotates the stack toward lower indices, carrying that zero to the highest slot. A barrier separates the up
    branch from the down branch. The ellipses omit adjacent swaps in the same order as their neighbors. MotzkinCXPrep
    applies the Hadamard before the counter update instead, which acts on none of its qubits, so the two orders prepare
    the same state, and it leaves out the topmost swap of a branch wherever that swap reaches past h_max(l) for the up
    branch or h_max(l - 1) for the down branch, since it only ever moves zeros there.
    The stages are named over the up wire: the two runs of swaps by braces, named for where they move a slot in the
    stack, s_1 being its top, and the three single gates by arrows, all the names standing on one line."""
    figure, axes = plt.subplots(figsize=(17.97, 8.7))
    figure.subplots_adjust(0, 0, 1, 1)
    label_size = 1.8 * WIRE_FONTSIZE * SITE_LABEL_SCALE
    forward_x, backward_x, wire_end = 5.4, 14, 16.6
    axes.set_xlim(-3.4, wire_end + 0.4)
    axes.set_ylim(-9.6, 1.45)
    axes.set_aspect("equal")
    axes.apply_aspect()
    for wire_y, name in ((0, r"$\mathrm{up}_\ell$"), (-1, r"$\mathrm{down}_\ell$"), (-2, r"$\mathrm{color}_\ell$"), (-3, r"$s_{w_\ell}$"),
                         (-4, r"$s_{w_\ell-1}$"), (-5, r"$s_{w_\ell-2}$"), (-7, "$s_3$"), (-8, "$s_2$"), (-9, "$s_1$")):
        for start, end in ((0, forward_x - 0.55), (forward_x + 0.55, backward_x - 0.55), (backward_x + 0.55, wire_end)):
            axes.plot([start, end], [wire_y, wire_y], color="black", linewidth=1.3, zorder=1)
        for dots_x in (forward_x, backward_x):
            draw_dots(axes, [dots_x - 0.28, dots_x, dots_x + 0.28], [wire_y] * 3)
        axes.text(-0.1, wire_y, name, ha="right", va="center", fontsize=label_size)
    for dots_x in (-0.55, forward_x, backward_x):
        draw_dots(axes, [dots_x] * 3, [-5.7, -6, -6.3])
    _, reach = draw_box(axes, 1.3, -2, -2, "$H$", PREP_COLOR, BOX_FONTSIZE * SITE_BOX_SCALE)
    draw_control(axes, 1.3, -2 + reach, 0)
    for x, (first_y, second_y) in zip((2.6, 4, 6.8), ((-3, -4), (-4, -5), (-8, -9))):
        draw_swap(axes, x, 0, first_y, second_y)
    draw_cx(axes, 7.9, (-2,), -9)
    draw_barrier(axes, 8.7)
    draw_swap(axes, 10.1, -1, -2, -9)
    for x, (first_y, second_y) in zip((11.2, 12.6, 15.4), ((-8, -9), (-7, -8), (-3, -4))):
        draw_swap(axes, x, -1, first_y, second_y)
    draw_brace(axes, 0.85, 7.05, 2.35, -0.5, "shift down", label_size, horizontal=True)
    draw_brace(axes, 0.85, 15.65, 10.95, -0.5, "shift up", label_size, horizontal=True)
    # The single gates have nothing to gather, so their names stand on the line of the brace labels and point. The
    # write and the exchange are controlled on the color and down wires, so their arrows reach past the wires above to
    # those controls.
    label_y = axes.texts[-1].get_position()[1]
    for name, x, tip_y in (("new color", 1.3, 0.25), ("write", 7.9, -1.75), ("take color", 10.1, -0.75)):
        axes.annotate(name, (x, tip_y), (x, label_y), ha="center", va="bottom", fontsize=label_size,
                      arrowprops={"arrowstyle": "-|>", "mutation_scale": 20, "color": "black", "linewidth": 1.5, "shrinkA": 3, "shrinkB": 0})
    axes.axis("off")
    save_figure(figure, "circuits", "update_color_cx")


def plot_color_update_schematic():
    """Draws and saves the color update of one site, the controlled Hadamard and the three controlled reversals that
    MotzkinDepthPrep emits for it.
    The stack slots run up to w_l, the larger of h_max(l - 1) and h_max(l), since the stack holds up to the first of
    these before the site and up to the second after it. The first reversal reads up XOR down, with the down qubit
    restored immediately afterward. The up branch then reverses slots s_2 through s_w_l, draws a fresh color with a
    Hadamard and copies it to s_1 with a CX; the down branch reverses the color together with every stack slot, which
    takes the color of the step it closes off the stack. The Hadamard and the CX precede the down reversal here because
    the two step flags are mutually exclusive on valid inputs, allowing everything the up branch does to share one block.
    The same order is what lets the CX go without a control on the up qubit: the color qubit of every site not stepping
    up is still clear before the down reversal fills it. MotzkinDepthPrep applies the Hadamard before the counter update
    instead, which acts on none of its qubits, so the two orders prepare the same state.
    The color wire sits below s_1 so reversing the displayed extended stack matches the native register order."""
    figure, axes = plt.subplots(figsize=(12.95, 5.8))
    figure.subplots_adjust(0, 0, 1, 1)
    label_size, wire_end = 1.5 * WIRE_FONTSIZE * SITE_LABEL_SCALE, 12.25
    axes.set_xlim(-3.7, wire_end + 0.4)
    axes.set_ylim(-5.9, 0.6)
    axes.set_aspect("equal")
    axes.apply_aspect()
    for wire_y, name in ((0, r"$\mathrm{up}_\ell$"), (-1.3, r"$\mathrm{down}_\ell$"), (-2.6, r"$s_{w_\ell}\ldots s_2$"),
                         (-4, "$s_1$"), (-5.3, r"$\mathrm{color}_\ell$")):
        axes.plot([0, wire_end], [wire_y, wire_y], color="black", linewidth=1.3, zorder=1)
        axes.text(-0.1, wire_y, name, ha="right", va="center", fontsize=label_size)
    axes.plot([0.38, 0.62], [-2.73, -2.47], color="black", linewidth=1.3)
    axes.text(0.5, -2.38, r"$w_\ell-1$", ha="center", va="bottom", fontsize=label_size)
    draw_cx(axes, 1.5, (0,), -1.3)
    width, reach = draw_box(axes, 2.65, -2.6, -4, "reverse", STACK_COLOR, BOX_FONTSIZE * SITE_BOX_SCALE)
    draw_control(axes, 2.65, -2.6 + reach, -1.3)
    draw_cx(axes, 3.8, (0,), -1.3)
    # The 21-point CX targets determine the outer edges of the two stages containing a CX.
    marker_reach = 10.5 * figure.dpi / (72 * axes.transData.get_matrix()[0, 0])
    # Each barrier extends 0.2 units on either side, with the same clear gap beyond both edges.
    barrier_gap = 0.35
    push_x = 3.8 + marker_reach + 2 * (barrier_gap + 0.2) + width / 2
    _, reach = draw_box(axes, push_x, -2.6, -2.6, "reverse", STACK_COLOR, BOX_FONTSIZE * SITE_BOX_SCALE)
    draw_control(axes, push_x, -2.6 + reach, 0)
    _, reach = draw_box(axes, push_x + 1.35, -5.3, -5.3, "$H$", PREP_COLOR, BOX_FONTSIZE * SITE_BOX_SCALE)
    draw_control(axes, push_x + 1.35, -5.3 + reach, 0)
    write_x = push_x + 2.5
    draw_cx(axes, write_x, (-5.3,), -4)
    pop_x = write_x + marker_reach + 2 * (barrier_gap + 0.2) + width / 2
    _, reach = draw_box(axes, pop_x, -2.6, -5.3, "reverse", STACK_COLOR, BOX_FONTSIZE * SITE_BOX_SCALE)
    draw_control(axes, pop_x, -2.6 + reach, -1.3)
    for gate_x in (3.8, write_x):
        draw_barrier(axes, gate_x + marker_reach + barrier_gap + 0.2)
    axes.axis("off")
    save_figure(figure, "circuits", "update_color")


def plot_fredkin_stack_schematic():
    """Draws and saves the FredkinAncillaPrep stack update with its one uncontrolled and two controlled reversals.
    A Fredkin site always steps, so the first reversal, which push and pop share, needs no control, and a site has no
    down qubit to mark a pop with, the up qubit left clear doing that instead. The up branch then reverses slots s_2
    through s_w_l, w_l being the larger of h_max(l - 1) and h_max(l), and copies the color to s_1 with a CX, and the down
    branch reverses the color together with every stack slot. The CX precedes the down reversal, as in
    plot_color_update_schematic, which is what lets it go without a control on the up qubit. The color wire sits below
    s_1 so reversing the displayed extended stack matches the native register order."""
    figure, axes = plt.subplots(figsize=(10.3, 4.12))
    figure.subplots_adjust(0, 0, 1, 1)
    label_size, wire_end = 1.5 * WIRE_FONTSIZE * SITE_LABEL_SCALE, 9.3
    axes.set_xlim(-3.7, wire_end + 0.4)
    axes.set_ylim(-4.6, 0.6)
    axes.set_aspect("equal")
    axes.apply_aspect()
    for wire_y, name in ((0, r"$\mathrm{up}_\ell$"), (-1.3, r"$s_{w_\ell}\ldots s_2$"), (-2.7, "$s_1$"), (-4, r"$\mathrm{color}_\ell$")):
        axes.plot([0, wire_end], [wire_y, wire_y], color="black", linewidth=1.3, zorder=1)
        axes.text(-0.1, wire_y, name, ha="right", va="center", fontsize=label_size)
    axes.plot([0.38, 0.62], [-1.43, -1.17], color="black", linewidth=1.3)
    axes.text(0.5, -1.08, r"$w_\ell-1$", ha="center", va="bottom", fontsize=label_size)
    width, _ = draw_box(axes, 2.35, -1.3, -2.7, "reverse", STACK_COLOR, BOX_FONTSIZE * SITE_BOX_SCALE)
    # The 21-point CX targets determine the outer edge of the stage containing the write.
    marker_reach = 10.5 * figure.dpi / (72 * axes.transData.get_matrix()[0, 0])
    # Each barrier extends 0.2 units on either side, with the same clear gap beyond both edges.
    barrier_gap = 0.35
    push_x = 2.35 + width + 2 * (barrier_gap + 0.2)
    _, reach = draw_box(axes, push_x, -1.3, -1.3, "reverse", STACK_COLOR, BOX_FONTSIZE * SITE_BOX_SCALE)
    draw_control(axes, push_x, -1.3 + reach, 0)
    draw_cx(axes, push_x + 1.35, (-4,), -2.7)
    pop_x = push_x + 1.35 + marker_reach + 2 * (barrier_gap + 0.2) + width / 2
    _, reach = draw_box(axes, pop_x, -1.3, -4, "reverse", STACK_COLOR, BOX_FONTSIZE * SITE_BOX_SCALE)
    draw_control(axes, pop_x, -1.3 + reach, 0, 0)
    draw_barrier(axes, 2.35 + width / 2 + barrier_gap + 0.2)
    draw_barrier(axes, push_x + 1.35 + marker_reach + barrier_gap + 0.2)
    axes.axis("off")
    save_figure(figure, "circuits", "update_stack_fredkin")


def plot_reverse_schematic():
    """Draws and saves the eight-qubit reversal as swaps pairing the outer slots inward.
    Slot s_1 is at the bottom and s_8 is at the top. The four swaps act on disjoint pairs and may run in parallel;
    their columns are staggered only to keep the connectors distinct. The control of a controlled reversal is
    external to this operator, just as it is drawn outside the reversal blocks in plot_color_update_schematic."""
    figure, axes = plt.subplots(figsize=(6.8, 7.4))
    figure.subplots_adjust(0, 0, 1, 1)
    label_size, wire_end = 1.5 * WIRE_FONTSIZE * SITE_LABEL_SCALE, 6.4
    axes.set_xlim(-1.1, wire_end + 0.4)
    axes.set_ylim(-7.6, 0.6)
    axes.set_aspect("equal")
    axes.apply_aspect()
    for index in range(8):
        axes.plot([0, wire_end], [-index, -index], color="black", linewidth=1.3, zorder=1)
        axes.text(-0.1, -index, f"$s_{8 - index}$", ha="right", va="center", fontsize=label_size)
    for index in range(4):
        draw_swap(axes, 1.1 + 1.4 * index, None, -index, index - 7)
    axes.axis("off")
    save_figure(figure, "circuits", "reverse")


def plot_counter_schematic():
    """Draws and saves the counter update that follows one site, on a chain of any length.
    The step the site has just written has to be added to the height, which means adding one for a step up and taking
    one away for a step down. One increment serves both: negating a counter around an increment is what subtracting
    one from it comes to, so the counter is negated while the step is down, incremented, and negated back. What the
    increment runs on is the up qubit exclusive-ored into the down one, which stands for a step in either direction, a
    site never taking both. Only the low part of the counter is touched, the part that holds the height both before and
    after this step. Past the middle of the chain the height before the step can need one bit more than the height after
    it, and a decrement confined to the narrower part would lose its borrow out of the top bit."""
    figure, axes = plt.subplots(figsize=(7.7, 3.1))
    figure.subplots_adjust(0, 0, 1, 1)
    label_size, wire_end = 1.5 * WIRE_FONTSIZE * SITE_LABEL_SCALE, 8
    axes.set_xlim(-2, wire_end + 0.4)
    axes.set_ylim(-3.6, 0.6)
    axes.set_aspect("equal")
    # The aspect only reaches the coordinates at drawing time, and the boxes and braces below measure text
    # against them before that, so it is applied here and they read one scale across and down rather than two.
    axes.apply_aspect()
    for wire_y, name, width in ((0, r"$\mathrm{up}_\ell$", None), (-1, r"$\mathrm{down}_\ell$", None), (-2, None, r"$b_\ell$"), (-3, None, r"$H-b_\ell$")):
        axes.plot([0, wire_end], [wire_y, wire_y], color="black", linewidth=1.3, zorder=1)
        if name:
            axes.text(-0.1, wire_y, name, ha="right", va="center", fontsize=label_size)
        else:
            axes.plot([0.73, 0.97], [wire_y - 0.13, wire_y + 0.13], color="black", linewidth=1.3)
            axes.text(0.85, wire_y + 0.22, width, ha="center", va="bottom", fontsize=label_size)
    draw_brace(axes, -0.3, -1.95, -3.05, 0.23, "height\ncounter", label_size)

    box_size = 1.5 * BOX_FONTSIZE * SITE_BOX_SCALE
    for x, label in ((1.76, "$X$"), (4.23, "$+1$"), (6.7, "$X$")):
        _, reach = draw_box(axes, x, -2, -2, label, UPDATE_COLOR, box_size)
        draw_control(axes, x, -2 + reach, -1)
    for x in (2.93, 5.54):
        draw_cx(axes, x, (0,), -1)

    axes.axis("off")
    save_figure(figure, "circuits", "update_counter")


def plot_increment_schematic():
    """Draws and saves what the controlled increment of the counter update is made of, on a counter of any width.
    An increment flips the lowest qubit of the counter, flips the next one wherever the lowest was already set, and so
    on, so the carry into a qubit is the control ANDed with every counter qubit below it. Those carries are computed
    upward, one clean ancilla apiece, the last of them flips the top counter qubit, and the chain is then walked back
    down, each carry uncomputed and the qubit under it flipped as it goes. A counter a qubits wide takes a-1 ancillas,
    borrowed from the data qubits of the sites nothing has been written to yet, and they come back as they went in.
    The width here is the low part the update works on, and the control is the flag standing for a step in either
    direction."""
    figure, axes = plt.subplots(figsize=(13.7, 9))
    figure.subplots_adjust(0, 0, 1, 1)
    label_size = 2.25 * WIRE_FONTSIZE * SITE_LABEL_SCALE
    forward_x, backward_x, wire_end = 4, 11.8, 16.9
    for wire_y, name in ((0, r"$\mathrm{down}_\ell$"), (-1, "$h_1$"), (-2, "$g_1$"), (-3, "$h_2$"), (-4, "$g_2$"), (-6, r"$g_{b_\ell-3}$"),
                         (-7, r"$h_{b_\ell-2}$"), (-8, r"$g_{b_\ell-2}$"), (-9, r"$h_{b_\ell-1}$"), (-10, r"$g_{b_\ell-1}$"), (-11, r"$h_{b_\ell}$")):
        for start, end in ((0, forward_x - 0.55), (forward_x + 0.55, backward_x - 0.55), (backward_x + 0.55, wire_end)):
            axes.plot([start, end], [wire_y, wire_y], color="black", linewidth=1.3, zorder=1)
        for dots_x in (forward_x, backward_x):
            draw_dots(axes, [dots_x - 0.28, dots_x, dots_x + 0.28], [wire_y] * 3)
        axes.text(-0.1, wire_y, name, ha="right", va="center", fontsize=label_size)
    # The counter qubits and their carries alternate, which is what keeps every gate of the chain a local one.
    for dots_x in (-0.55, forward_x, backward_x):
        draw_dots(axes, [dots_x] * 3, [-4.6, -5, -5.4])

    # A step of the way down spends a carry and then discards it: the flip it controls comes first, its uncomputation
    # second, so the ellipsis there stands between whole steps just as the one on the way up stands between whole
    # carries. The flip of the lowest counter qubit closes the circuit alone, there being no carry under it to undo.
    for x, controls, target in ((1.4, (0, -1), -2), (2.7, (-2, -3), -4), (5.3, (-8, -9), -10), (6.6, (-10,), -11),
                                (7.9, (-8, -9), -10), (9.2, (-8,), -9), (10.5, (-6, -7), -8), (13.1, (-2,), -3),
                                (14.4, (0, -1), -2), (15.7, (0,), -1)):
        draw_cx(axes, x, controls, target)
    draw_barrier(axes, 5.95)

    axes.set_xlim(-1.3, wire_end + 0.4)
    axes.set_ylim(-11.6, 0.6)
    axes.set_aspect("equal")
    # The aspect only reaches the coordinates at drawing time, and the boxes and braces below measure text
    # against them before that, so it is applied here and they read one scale across and down rather than two.
    axes.apply_aspect()
    axes.axis("off")
    save_figure(figure, "circuits", "increment")


def draw_control(axes: Axes, x: float, box_edge_y: float, control_y: float, ctrl_state: int = 1):
    """Draws the connector by which a box is controlled on one value of a single qubit.
    The dot is round where the square of draw_read is not, the one being fired on a value and the other read for all.
    It is filled for a box firing on 1 and hollow for one firing on 0, as circuit drawings usually mark the two.
    :param axes: Axes receiving the connector.
    :param x: Horizontal position of the connector.
    :param box_edge_y: Height of the box edge the connector leaves from.
    :param control_y: Height of the controlling wire.
    :param ctrl_state: Value of the controlling qubit the box fires on."""
    axes.plot([x, x], [box_edge_y, control_y], color="black", linewidth=1.3, zorder=2)
    axes.plot([x], [control_y], marker="o", markersize=9, color="black", markerfacecolor="black" if ctrl_state else "white", zorder=4)


def plot_rotation_recursion():
    """Draws and saves the height-dependent rotation above the step that takes one qubit off the register it reads.
    Above it stands as the one gate it is: a register C of H qubits under a single rotation of the target, whose angle
    is whichever of the register's values is read. Below stands what that gate comes apart into once C is split by its
    highest qubit, the two boxes carrying the mean and the half difference of the two halves of the angle table. The
    mean is written as it stands and the difference conjugated by a CX from that highest qubit, which negates it
    wherever the qubit is set, so the two add on one of its values and cancel on the other. Both boxes read one qubit
    fewer than the gate they stand in for, which is what makes the step a recursion."""
    figure, axes = plt.subplots(figsize=(6.8, 4.3))
    figure.subplots_adjust(0, 0, 1, 1)
    label_size = WIRE_FONTSIZE * RECURSION_FONT_SCALE
    # The upper panel is the shorter of the two and stands centered over the lower one. A brace gathers the two wires
    # the lower one splits C into back to the one register they are.
    top_x, lower_y = 2.3, -2.8
    axes.set_xlim(-1.2, 8.3)
    axes.set_ylim(lower_y - 2.6, 0.6)
    axes.set_aspect("equal")
    # The aspect only reaches the coordinates at drawing time, and the boxes and braces below measure text
    # against them before that, so it is applied here and they read one scale across and down rather than two.
    axes.apply_aspect()
    panels = ((top_x, 3.3, ((0, "$t$", None), (-1, "$C$", "$H$"))),
              (0, 7.9, ((lower_y, "$t$", None), (lower_y - 1, None, "$H-1$"), (lower_y - 2, None, None))))
    for base_x, length, rows in panels:
        for wire_y, name, width in rows:
            axes.plot([base_x, base_x + length], [wire_y, wire_y], color="black", linewidth=1.3, zorder=1)
            if name:
                axes.text(base_x - 0.25, wire_y, name, ha="right", va="center", fontsize=label_size)
            if width:
                axes.plot([base_x + 0.38, base_x + 0.62], [wire_y - 0.13, wire_y + 0.13], color="black", linewidth=1.3)
                axes.text(base_x + 0.5, wire_y + 0.22, width, ha="center", va="bottom", fontsize=label_size)

    box_size = BOX_FONTSIZE * RECURSION_FONT_SCALE
    _, top_reach = draw_box(axes, top_x + 1.9, 0, 0, r"$R_y(A)$", PREP_COLOR, box_size)
    draw_read(axes, top_x + 1.9, -top_reach, -1)
    axes.arrow(3.95, -1.35, 0, -1.1, width=0.28, head_width=0.73, head_length=0.63, length_includes_head=True, color="black")
    draw_brace(axes, -0.3, lower_y - 0.95, lower_y - 2.05, 0.23, "$C$", label_size)
    for offset, label in ((1.9, "$R_y(A^{+})$"), (5.1, "$R_y(A^{-})$")):
        _, reach = draw_box(axes, offset, lower_y, lower_y, label, PREP_COLOR, box_size)
        draw_read(axes, offset, lower_y - reach, lower_y - 1)
    for offset in (3.5, 6.7):
        draw_cx(axes, offset, (lower_y - 2,), lower_y)

    axes.axis("off")
    save_figure(figure, "circuits", "rotation_recursion")


def draw_cx(axes: Axes, x: float, control_ys: tuple[float, ...], target_y: float):
    """Draws a CX or a Toffoli as the dots of its controls, the disc of its target and the line joining them all.
    A dot is round where the square of draw_read is not, an ordinary control being read for one of its values where
    a multiplexer is read for all of them. The dots and the line are drawn exactly as draw_control draws the connector
    of a controlled box, and only the target disc keeps the gate color.
    :param axes: Axes receiving the gate.
    :param x: Horizontal position of the gate.
    :param control_ys: Heights of the control wires.
    :param target_y: Height of the target wire."""
    heights = [*control_ys, target_y]
    axes.plot([x, x], [min(heights), max(heights)], color="black", linewidth=1.3, zorder=2)
    axes.plot([x] * len(control_ys), control_ys, marker="o", markersize=9, linestyle="none", color="black", zorder=4)
    axes.plot([x], [target_y], marker="o", markersize=21, linestyle="none", color=GATE_COLOR, zorder=4)
    axes.plot([x], [target_y], marker="+", markersize=12, color="white", markeredgewidth=2.2, zorder=5)


def plot_counter_update(site: int):
    """Draws and saves the counter update following one site, its complement, increment and uncomplement separated.
    Site 0 is drawn as the single CX its update comes down to rather than as the general block the code emits: the
    walk stands at zero there, so its down qubit is clear and the five gates around it cancel to that one.
    :param site: Index of the site whose counter update is drawn."""
    prep, circuit = OneColorMotzkinDepthPrep(), QuantumCircuit(UP, DOWN, COUNTER)
    if not site:
        circuit.cx(UP[0], COUNTER[0])
        save_circuit(circuit, [], f"{site}", f"update_counter{site}")
        return
    prep.update_registers(circuit, get_layout(site))
    # The increment is what the two CX gates turning the down qubit into a step flag enclose.
    flags = [index for index, instruction in enumerate(circuit.data) if list(instruction.qubits) == [UP[0], DOWN[0]]]
    save_circuit(circuit, [flags[0], flags[1] + 1], f"{site}", f"update_counter{site}")


def plot_finalization():
    """Draws and saves the forced step of the last site, which writes the step the counter names and empties it."""
    prep, circuit = OneColorMotzkinDepthPrep(), QuantumCircuit(UP, DOWN, COUNTER)
    prep.finalize_registers(circuit, get_layout(NUM_SITES - 1))
    save_circuit(circuit, [], "N", "finalize", False, 1)


def get_layout(site: int) -> Layout:
    """Lays one site out over the reduced qubit set its zoom-ins are drawn on, its step pair and the height counter.
    The counter is as wide as the site's own place in the walk makes it, so the qubits the site leaves alone are the
    ones the walk cannot have reached yet.
    :param site: Index of the site being laid out.
    :return: Layout of that site over the step pair and the counter of the drawing."""
    height_size = OneColorMotzkinLayout.get_required_height_size(NUM_SITES, site)
    return OneColorMotzkinLayout(NUM_SITES, site, [0, 1, 1], [], [2 + bit for bit in range(height_size)], [])


def save_circuit(circuit: QuantumCircuit, cuts: list[int], subscript: str, name: str, idle_wires: bool = True, qubit_offset: int = 0):
    """Draws and saves a circuit with barriers inserted before the given instructions.
    Every zoom-in runs on the same pair of step qubits, named for the direction they hold and nothing else, so the two
    labels the drawer writes for them are subscripted here with the site whose step the drawing is about. The drawer
    writes every register name in italics, which the step qubits are rewritten out of, their names being words rather
    than the symbols italics are for, so that they read as the hand-drawn figures do.
    :param circuit: Circuit whose gates are drawn.
    :param cuts: Indices of the instructions each barrier goes in front of.
    :param subscript: Subscript given to the step qubits, naming the site they belong to.
    :param name: Stem of the output file name.
    :param idle_wires: Whether to keep the wires no gate of the drawing touches.
    :param qubit_offset: Offset added to numeric qubit indices in the displayed register labels."""
    split = QuantumCircuit(*circuit.qregs)
    for index, instruction in enumerate(circuit.data):
        if index in cuts:
            split.barrier()
        split.append(instruction)

    figure = split.draw("mpl", fold=-1, scale=DRAW_SCALE, idle_wires=idle_wires)
    # The drawer paints a CX in the gate color throughout, where draw_cx leaves that color to the target alone, so the
    # control dots, the small discs of that color, and the lines of that color joining them to the target turn black.
    control_dots = [patch for patch in figure.axes[0].patches if isinstance(patch, Circle) and patch.radius < 0.15]
    for artist in control_dots + figure.axes[0].lines:
        if same_color(artist.get_facecolor() if isinstance(artist, Circle) else artist.get_color(), GATE_COLOR):
            artist.set_color("black")
    for text in figure.axes[0].texts:
        # A register label is its name in braces, carrying an index only where the register holds more than one qubit.
        label = re.fullmatch(r"\$\{(\w+)\}(?:_\{(\d+)\})?\$", text.get_text())
        if label:
            # The counter keeps the italics of a symbol, standing for the height as it does, where the step qubits
            # are set upright, and it carries its own index where they take the site of the drawing for one.
            written = rf"\mathrm{{{label[1]}}}" if label[1] in (UP.name, DOWN.name) else label[1]
            text.set_text(rf"${written}_{{{int(label[2]) + qubit_offset if label[2] else subscript}}}$")
            # The drawer sizes its axes to the labels it wrote itself and clips to them, which would cut into a
            # longer one put in their place, so the rewritten labels are freed of that clip before being measured.
            text.set_clip_on(False)
    save_figure(figure, "circuits", name)


def plot_walks():
    """Draws and saves the lattice path of every walk the preparation leaves with amplitude, one picture each.
    All paths are drawn over the same lattice, so a prefix is told from a finished word by where it breaks off and by
    the height it breaks off at, which is the height its counter holds."""
    for steps in get_live_walks(OneColorMotzkinDepthPrep.build_completion_counts(NUM_SITES)):
        figure, axes = plt.subplots(figsize=(3.4, 2.1))
        figure.subplots_adjust(0, 0, 1, 1)
        draw_walk(axes, steps, [WALK_COLORS[0]] * len(steps), NUM_SITES, NUM_SITES // 2)
        word = "".join(STEP_LETTERS[step] for step in steps)
        save_figure(figure, "walks", f"site{len(steps) - 1}_{word}")


def plot_colored_walks():
    """Draws and saves one 2-colored word of each family, the walks the colored preparations of the repo build.
    A colored walk carries a color on every step away from zero and on the step back that closes it, the two having to
    agree: a step down closes the innermost step up still open, exactly as a bracket closes the innermost open one, so
    the colors pair up nested. A Motzkin site may also stand still, and that flat step belongs to no pair and takes no
    color; a Fredkin site has to step, which is what leaves its walk a Dyck path."""
    for family, walk in COLORED_WALKS.items():
        figure, axes = plt.subplots(figsize=(5.4, 2.1))
        figure.subplots_adjust(0, 0, 1, 1)
        steps = [step for step, _ in walk]
        colors = [FLAT_COLOR if color is None else WALK_COLORS[color] for _, color in walk]
        draw_walk(axes, steps, colors, len(steps), max(accumulate(steps)), marker="none", first_site=1)
        save_figure(figure, "walks", f"{family}_path")


def draw_walk(axes: Axes, steps: list[int], colors: list[str], num_sites: int, max_height: int, marker: str = "o", first_site: int = 0):
    """Draws a walk as the path its steps trace over the lattice of the chain it belongs to.
    Every step is drawn in its own color, with optional vertex markers.
    :param axes: Axes receiving the walk.
    :param steps: Steps of the walk, +1 for up, 0 for flat and -1 for down.
    :param colors: Color of each step.
    :param num_sites: Number of sites the chain holds, which is how wide the lattice runs.
    :param max_height: Highest level the lattice reaches.
    :param marker: Vertex marker style, or "none" to omit markers.
    :param first_site: Index the site axis labels the first site with."""
    for site in range(num_sites + 1):
        axes.plot([site, site], [0, max_height], color="0.85", linewidth=0.9, zorder=0)
    for height in range(max_height + 1):
        axes.plot([0, num_sites], [height, height], color="0.85", linewidth=0.9, zorder=0)
    heights = [0, *accumulate(steps)]
    for site, color in enumerate(colors):
        axes.plot([site, site + 1], heights[site:site + 2], color=color, linewidth=2.8, marker=marker, markersize=8, zorder=2)

    axes.set_xlim(-0.35, num_sites + 0.35)
    axes.set_ylim(-0.35, max_height + 0.35)
    axes.set_aspect("equal")
    # The aspect only reaches the coordinates at drawing time, and the boxes and braces below measure text
    # against them before that, so it is applied here and they read one scale across and down rather than two.
    axes.apply_aspect()
    # A site is the step between two lattice points, so its tick goes under the middle of that step rather than an end.
    axes.set_xticks([site + 0.5 for site in range(num_sites)], [str(site + first_site) for site in range(num_sites)])
    axes.set_yticks(range(max_height + 1))
    axes.set_xlabel("site", fontsize=13)
    axes.set_ylabel("height", fontsize=13)
    axes.tick_params(labelsize=11, length=3)
    for spine in axes.spines.values():
        spine.set_visible(False)


def plot_state_tree():
    """Draws and saves the state standing after each site as a line of its own, one line per site of the chain.
    A site not yet written holds a flat step, so every line is already a state over the whole chain and its words grow
    a letter at a time down the figure. The weight of a word is the number of ways it can still be completed out of
    the 9 words of the chain, and the arrows leaving it are how that number is split among the words it grows into.
    The sites not yet written are set in a color of their own, and the ket after the word is the height register,
    holding the height the written sites reach. The lines are laid out so that a word sits above the block of words it
    grows into, which keeps the arrows apart."""
    counts = OneColorMotzkinDepthPrep.build_completion_counts(NUM_SITES)
    rows = [[[]], *([] for _ in range(NUM_SITES))]
    for steps in get_live_walks(counts):
        rows[len(steps)].append(steps)

    figure, axes = plt.subplots(figsize=(20, 5.4))
    figure.subplots_adjust(0, 0, 1, 1)
    positions = []
    for row, terms in enumerate(rows):
        offset = -(len(terms) - 1) / 2
        positions.append([offset + index for index in range(len(terms))])
        for index, steps in enumerate(terms):
            prepared, unprepared, height = "".join(STEP_LETTERS[step] for step in steps), STEP_LETTERS[0] * (NUM_SITES - row), sum(steps)
            # Mathtext colors a whole text at once, and separate texts lose the overhang of the slanted letters over their
            # neighbors, so the term is laid out once as glyph outlines and the unprepared sites are filled in a color of
            # their own. They are the glyphs right before the closing bracket of the word and the height ket after it.
            glyphs, glyph_map, rects = text_to_path.get_glyphs_mathtext(
                FontProperties(), rf"$\sqrt{{{counts[NUM_SITES - row][height]}/9}}\,|{prepared}{unprepared}\rangle|{height}\rangle$")
            unprepared_end = len(glyphs) - len(str(height)) - 3
            outlines = [[MplPath(*rect) for rect in rects], []]
            for position, (glyph, x, y, scale) in enumerate(glyphs):
                outlines[unprepared_end - len(unprepared) <= position < unprepared_end].append(
                    MplPath(glyph_map[glyph][0] * scale + (x, y), glyph_map[glyph][1]))
            paths = [MplPath.make_compound_path(*outline) for outline in outlines]
            transform = Affine2D().translate(*-MplPath.make_compound_path(*paths).get_extents().get_points().mean(axis=0)) \
                .scale(TREE_FONTSIZE / text_to_path.FONT_SCALE / 72) + figure.dpi_scale_trans + ScaledTranslation(offset + index, -row, axes.transData)
            box, _ = [axes.add_artist(PathPatch(path, facecolor=color, edgecolor="none", transform=transform))
                      for path, color in zip(paths, ("black", TREE_UNPREPARED_COLOR))]
            if index:
                axes.text(offset + index - 0.5, -row, "$+$", ha="center", va="center", fontsize=TREE_FONTSIZE)
            else:
                axes.annotate(rf"$|M_4; \ell = {row}\rangle\,=$" if row < NUM_SITES else r"$|M_4\rangle\,=$", (0, 0.5), xycoords=box,
                              xytext=(-TREE_LABEL_GAP * TREE_FONTSIZE, 0), textcoords="offset points", ha="right", va="center", fontsize=TREE_FONTSIZE)
            if row:
                axes.annotate("", xy=(offset + index, -row + 0.24), xytext=(positions[row - 1][rows[row - 1].index(steps[:-1])], -row + 0.76),
                              arrowprops=dict(arrowstyle="-|>", color=ARROW_COLOR, linewidth=1.3, shrinkA=0, shrinkB=0))

    axes.set_xlim(-5.9, 4.6)
    axes.set_ylim(-NUM_SITES - 0.4, 0.4)
    axes.axis("off")
    save_figure(figure, "states", "state_tree")


def get_live_walks(counts: list[list[int]]) -> list[list[int]]:
    """Enumerates the walks the preparation leaves with amplitude, of every length from one site to the whole chain.
    A walk keeps its amplitude while it has stayed at or above zero and can still fall back to zero within the sites
    that remain, which is exactly where its completion count is nonzero. Walks that have run out of completions are
    where the preparation's rotation angles come out zero, so they are the ones the finished state does not hold.
    :param counts: Completion-count table indexed by remaining sites and current height.
    :return: Step sequences, each a list of +1 for an up step, 0 for a flat one and -1 for a down step."""
    def extend(steps: list[int], height: int):
        """Records the walk standing so far, then every live one-step extension of it.
        :param steps: Steps the walk has taken.
        :param height: Height those steps leave it at."""
        if steps:
            walks.append(steps)
        if len(steps) == num_sites:
            return
        for step in (1, 0, -1):
            if height + step >= 0 and counts[num_sites - len(steps) - 1][height + step]:
                extend([*steps, step], height + step)

    num_sites, walks = len(counts) - 1, []
    extend([], 0)
    return walks


def save_figure(figure: Figure, folder: str, name: str):
    """Saves a drawn figure cropped to the pixels it actually draws on, and shows it.
    The drawer's own tight box is measured from the boxes the labels reserve rather than the ink they lay down, and
    those boxes run past the ink by an ascent and a descent, so the saved image is cropped a second time to the
    pixels that are not white. What is left has no margin at all, a document putting its own around what it includes.
    The first box is padded before the second crop takes the padding away, those reserved boxes being narrower than
    the ink of a slanted or an overhanging glyph, which the tight box on its own would cut into.
    :param figure: Figure holding the drawing.
    :param folder: Subfolder of the example directory the figure belongs to.
    :param name: Stem of the output file name."""
    (EXAMPLE_DIR / folder).mkdir(parents=True, exist_ok=True)
    target = EXAMPLE_DIR / folder / f"{name}.png"
    figure.savefig(target, dpi=DPI, bbox_inches="tight", pad_inches=0.1)
    image = Image.open(target).convert("RGB")
    image.crop(ImageChops.invert(image).getbbox()).save(target, dpi=(DPI, DPI))
    plt.show()
    plt.close(figure)


if __name__ == "__main__":
    plot_overview()
    plot_overview_colored()
    plot_site_schematic()
    plot_color_schematic()
    plot_color_update_cx_schematic()
    plot_color_update_schematic()
    plot_fredkin_stack_schematic()
    plot_reverse_schematic()
    plot_counter_schematic()
    plot_increment_schematic()
    plot_rotation_recursion()
    for prepared_sites in range(NUM_SITES - 1):
        plot_site_preparation(prepared_sites)
        plot_counter_update(prepared_sites)
    plot_finalization()
    plot_walks()
    plot_colored_walks()
    plot_state_tree()
