"""Property tests for the OCR line boxes and their reading order (argus_retina.ocr, #75).

``to_box`` turns a detector's four corner points into ``[x, y, w, h]``; ``reading_order`` sorts the lines into rows,
top to bottom, then left to right within a row. A row is the lines whose vertical centres are within half a typical
line height of the row's first line, so the order is not a plain sort by ``(y, x)``: the properties below are what
that rule guarantees for any two lines.
"""

from __future__ import annotations

from statistics import median
from types import SimpleNamespace
from typing import Any

import numpy as np
from hypothesis import example, given
from hypothesis import strategies as st

from argus_retina.ocr import reading_order, to_box, to_lines

coords = st.one_of(
    st.integers(-50, 5000), st.floats(-50, 5000, allow_nan=False, width=32), st.floats(-1e12, 1e12, allow_nan=False)
)
points = st.tuples(coords, coords)
# A detector's quad is four corners in any order and any winding; a degenerate one repeats a corner.
quads = st.lists(points, min_size=4, max_size=4)


@given(quads, st.booleans())
@example([(0, 0), (0, 0), (0, 0), (0, 0)], False)
@example([(-0.5, -0.5), (-0.2, -0.5), (-0.2, -0.1), (-0.5, -0.1)], False)
@example([(10, 5), (2, 5), (2, 1), (10, 1)], True)
def test_a_box_has_whole_non_negative_width_and_height_and_spans_its_quad(quad, as_array) -> None:
    x, y, w, h = to_box(np.array(quad, dtype=np.float64) if as_array else quad)
    assert all(type(v) is int for v in (x, y, w, h))
    assert w >= 0 and h >= 0
    xs, ys = [float(p[0]) for p in quad], [float(p[1]) for p in quad]
    # The box starts at the smallest corner and ends at the largest, each cut to a whole pixel.
    assert (x, x + w) == (int(min(xs)), int(max(xs)))
    assert (y, y + h) == (int(min(ys)), int(max(ys)))
    if min(xs) >= 0 and min(ys) >= 0:  # inside the image: every corner is in the box, to the pixel
        assert all(x <= px < x + w + 1 for px in xs)
        assert all(y <= py < y + h + 1 for py in ys)


@given(quads, st.permutations(range(4)))
def test_a_box_does_not_depend_on_the_order_of_the_corners(quad, order) -> None:
    assert to_box([quad[i] for i in order]) == to_box(quad)


# ── reading_order ───────────────────────────────────────────────────────────

boxes = st.tuples(st.integers(0, 400), st.integers(0, 400), st.integers(0, 120), st.integers(0, 60))
line_lists = st.lists(boxes, max_size=12).map(
    lambda bs: [{"class": "text", "score": 0.9, "box": list(b), "text": f"line {i}"} for i, b in enumerate(bs)]
)


def centre(line: dict[str, Any]) -> float:
    return line["box"][1] + line["box"][3] / 2


@given(line_lists)
@example([])
def test_reading_order_is_a_permutation_in_rows_top_to_bottom_then_left_to_right(lines) -> None:
    ordered = reading_order(lines)
    # The same lines, each once: nothing dropped, copied or changed.
    assert sorted(map(id, ordered)) == sorted(map(id, lines))
    if not lines:
        return
    half = median(line["box"][3] for line in lines) / 2
    for i, first in enumerate(ordered):
        for second in ordered[i + 1 :]:
            if centre(first) <= centre(second):
                continue  # top to bottom
            # A line read before one above it shares its row: within half a line height, and to its left.
            assert centre(first) - centre(second) <= half, (first, second)
            assert first["box"][0] <= second["box"][0], (first, second)


@given(line_lists)
def test_lines_more_than_half_a_line_height_apart_are_read_top_to_bottom(lines) -> None:
    ordered = reading_order(lines)
    if not lines:
        return
    half = median(line["box"][3] for line in lines) / 2
    place = {id(line): i for i, line in enumerate(ordered)}
    for upper in lines:
        for lower in lines:
            if centre(lower) - centre(upper) > half:
                assert place[id(upper)] < place[id(lower)]


@given(line_lists)
def test_lines_on_one_baseline_are_read_left_to_right(lines) -> None:
    for line in lines:  # one row: the same top and height
        line["box"][1], line["box"][3] = 10, 20
    xs = [line["box"][0] for line in reading_order(lines)]
    assert xs == sorted(xs)


@given(line_lists)
def test_reading_order_of_lines_already_in_order_changes_nothing(lines) -> None:
    once = reading_order(lines)
    assert list(map(id, reading_order(once))) == list(map(id, once))


@given(st.lists(st.tuples(quads, st.text(max_size=6), st.floats(0, 1)), max_size=8))
def test_rapidocr_output_becomes_one_line_per_non_blank_text_in_reading_order(found) -> None:
    result = SimpleNamespace(
        txts=[text for _, text, _ in found] or None,
        scores=[score for _, _, score in found],
        boxes=[quad for quad, _, _ in found],
    )
    lines = to_lines(result)
    assert sorted(line["text"] for line in lines) == sorted(text for _, text, _ in found if text.strip())
    assert all(line["class"] == "text" and line["box"][2] >= 0 and line["box"][3] >= 0 for line in lines)
    assert list(map(id, reading_order(lines))) == list(map(id, lines))
