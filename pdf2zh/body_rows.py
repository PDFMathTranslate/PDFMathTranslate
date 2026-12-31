"""Distribute translated prose over measured rows from the source PDF."""

from bisect import bisect_left, bisect_right
from itertools import accumulate
import math
import re
import unicodedata

from pdf2zh.paragraph_indent import has_first_line_indent

MAX_BODY_ROWS = 64


def regular_body_rows(boxes, column_examples=()):
    """Match regular prose rows with a first-line indent or a justified column."""
    if not 2 <= len(boxes) <= MAX_BODY_ROWS:
        return False
    if any(
        not box
        or len(box) != 4
        or not all(math.isfinite(v) for v in box)
        or box[2] <= box[0]
        or box[3] <= box[1]
        for box in boxes
    ):
        return False
    if len(boxes) == 2:
        first, last = boxes
        if last[2] > first[2] + 1 or last[1] < first[3] - 1:
            return False
        # Two lines alone cannot establish a text column or its leading.
        # Require a longer native run with this same inset, column and pitch.
        key = _column_geometry(first, last)
        return any(
            all(abs(v - w) <= 1 for v, w in zip(key, example))
            for example in column_examples
        )
    left = boxes[1][0]
    rows = [(x, y, bottom) for x, y, _, bottom in boxes]
    right = max(b[2] for b in boxes)
    if abs(boxes[0][0] - left) <= 1:
        # A flush first row has no indent to identify a paragraph. Require a
        # common right edge on every nonfinal row, as in justified journal text.
        if any(abs(b[2] - right) > 1 for b in boxes[:-1]):
            return False
    elif not has_first_line_indent(rows, left, right, ()):
        return False
    pitch = boxes[1][1] - boxes[0][1]
    return (
        pitch > 0
        and all(abs(b[0] - left) <= 1 for b in boxes[1:])
        and all(
            abs(b[1] - a[1] - pitch) <= 1 and b[1] >= a[3] - 1
            for a, b in zip(boxes, boxes[1:])
        )
    )


def _column_geometry(first, second):
    return (first[0], second[0], first[2], first[3] - first[1], second[1] - first[1])


def body_column_examples(page):
    examples = set()
    for block in page.get_text("dict", flags=0)["blocks"]:
        lines = block.get("lines", ())
        for a, b, c in zip(lines, lines[1:], lines[2:]):
            if any(line["wmode"] or tuple(line["dir"]) != (1, 0) for line in (a, b, c)):
                continue
            first, second, third = a["bbox"], b["bbox"], c["bbox"]
            if abs(first[2] - second[2]) <= 1 and regular_body_rows(
                (first, second, third)
            ):
                examples.add(_column_geometry(first, second))
    return examples


def indented_body_rows(boxes):
    """Return whether a short source block specifically has a first-line indent."""
    return (
        len(boxes) <= 8 and regular_body_rows(boxes) and boxes[0][0] > boxes[1][0] + 1
    )


# Prefer ordinary tracking. In sparse translations only Han-to-Han boundaries
# may share the remaining shortfall after the normal spacing budget is spent.
_PREFERRED_BODY_GAP_EM = 2 / 3
MAX_BODY_GAP_EM = 1.0
HAN_GAP_RESERVE_EM = 1 / 3


_OPEN = "（〔【《〈「『〖［“‘([{"
_CLOSE = "，。！？；：、）〕】》〉」』〗］”’…,.!?;:%)]}"
_END = "，。！？；：、,;!?"


def _in_word(c):
    return c in "._/\\+'’%‐‑–−-\ufffc" or (
        (c.isalnum() or unicodedata.category(c).startswith("M"))
        and unicodedata.east_asian_width(c) not in ("W", "F")
    )


def can_break_body_line(text, index):
    prev, nxt = text[index - 1 : index + 1]
    if (
        prev in _OPEN
        or nxt in _CLOSE
        or unicodedata.combining(nxt)
        or prev in "\u00a0\u202f\u2060\u200d\u2011"
        or nxt in "\u00a0\u202f\u2060\u200d\u2011"
    ):
        return False
    # A numeric infix belongs to both adjacent digits (Unicode LB25).
    # The opening side of ASCII commas and colons is already covered by _CLOSE.
    if prev in ",:" and nxt.isdecimal() and index >= 2 and text[index - 2].isdecimal():
        return False
    if prev.isspace():
        return text[:index].rstrip()[-1:] not in _OPEN
    if nxt.isspace():
        return False
    return not (_in_word(prev) and _in_word(nxt))


def is_han_gap(a, b):
    # Include compatibility ideographs used by embedded PDF fonts.
    prefix = ("CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-")
    return unicodedata.name(a, "").startswith(prefix) and unicodedata.name(
        b, ""
    ).startswith(prefix)


def justification_limit(text, size):
    """Bound additional spacing without tracking inside Western identifiers."""
    gaps = sum(can_break_body_line(text, i) for i in range(1, len(text)))
    return size * gaps * MAX_BODY_GAP_EM


def body_ranges(rows, text, advances, *, compressions=None):
    """Choose legal line breaks proportional to the source lines' ink widths.

    The renderer measures each chosen line again with the actual output font.
    """
    widths = [r.right - r.left for r in rows]
    size = getattr(rows[0], "size", max(advances, default=0.0)) if rows else 0.0
    if (
        not math.isfinite(size)
        or size <= 0
        or not widths
        or len(advances) != len(text)
        or not text.strip()
        or not re.search(r"[\u3400-\u9fff]", text)
        or len(text) > 4096
        or any(not math.isfinite(x) or x < 0 for x in advances)
        or any(not math.isfinite(w) or w <= 0 for w in widths)
    ):
        return None
    # Compression is the measured removable bearing before each character.
    # A break must not count the seam outside the selected line.
    if compressions is not None and (
        len(compressions) != len(text)
        or any(not math.isfinite(v) or v < 0 for v in compressions)
    ):
        return None
    shrink = [0, *accumulate(compressions)] if compressions is not None else None
    pos = [0, *accumulate(advances)]
    total = sum(widths)
    if pos[-1] < 0.55 * total or pos[-1] - (shrink[-1] if shrink else 0) > 1.01 * total:
        return None
    # A line can expand only at legal boundaries. Count them once, excluding
    # both endpoints of each candidate so the break itself adds no spacing.
    legal = [False, *(can_break_body_line(text, i) for i in range(1, len(text)))]
    counts = [0, *accumulate(legal)]
    han_counts = [0, 0, *accumulate(is_han_gap(a, b) for a, b in zip(text, text[1:]))]
    stops = [i for i, allowed in enumerate(legal) if allowed]
    # Whitespace at a physical line boundary is discarded by both renderers.
    n = len(text)
    left_trim, right_trim = list(range(n + 1)), list(range(n + 1))
    for i in range(n - 1, -1, -1):
        if text[i].isspace():
            left_trim[i] = left_trim[i + 1]
    for i in range(1, n + 1):
        if text[i - 1].isspace():
            right_trim[i] = right_trim[i - 1]

    costs = {0: (0.0, 0.0, 0.0, 0.0, 0.0)}
    parents = []
    max_shrink = shrink[-1] if shrink else 0.0
    for row, width in enumerate(widths, 1):
        ends = [n] if row == len(widths) else stops
        # Both legal ends and retained starts are in reading order. Their
        # prefix advances are monotone even across zero-width characters.
        starts = list(costs)
        starts_at = [pos[left_trim[i]] for i in starts]
        best, parent = {}, {}
        for end in ends:
            right = right_trim[end]
            low = bisect_left(starts_at, pos[right] - width - max_shrink - 0.0100001)
            high = bisect_right(starts_at, pos[right] - width * 0.22 + 1e-7, low)
            for j in range(low, high):
                start = starts[j]
                left = left_trim[start]
                cost = costs[start]
                used = pos[right] - pos[left]
                if used < width * 0.22:
                    continue
                tightening = max(0.0, used - width)
                room = shrink[right] - shrink[left + 1] if shrink else 0.0
                if tightening > room + 0.01:
                    continue
                gaps = counts[right] - counts[left + 1]
                slack = max(0.0, width - used)
                gap_width = gaps * size
                over_normal = max(0.0, slack - gap_width * MAX_BODY_GAP_EM)
                han_gaps = han_counts[right] - han_counts[left + 1]
                remaining = max(0.0, over_normal - han_gaps * size * HAN_GAP_RESERVE_EM)
                preferred = gap_width * _PREFERRED_BODY_GAP_EM
                extra = max(0.0, slack - preferred)
                stretch = min(1.0, slack / preferred) if preferred else 0.0
                penalty = 0.0 if end == len(text) or text[end - 1] in _END else 0.04
                # Among equally reachable endpoints, prefer the breaks that
                # need least expansion beyond ordinary paragraph tracking.
                score = (
                    cost[0] + remaining**2,
                    cost[1] + tightening**2,
                    cost[2] + over_normal**2,
                    cost[3] + extra**2,
                    cost[4] + stretch**3 + penalty,
                )
                if end not in best or score < best[end]:
                    best[end] = score
                    parent[end] = start
        if not best:
            return None
        costs = best
        parents.append(parent)
    ranges = []
    end = n
    for parent in reversed(parents):
        start = parent[end]
        ranges.append((start, end))
        end = start
    return ranges[::-1]
