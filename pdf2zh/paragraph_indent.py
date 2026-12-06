"""Source-row geometry shared by PDF layout engines (coordinates in points)."""


def indent_examples(left, right, rows):
    """Yield inset examples supported by two flush continuation rows."""
    for (x, top, bottom), second, third in zip(rows, rows[1:], rows[2:]):
        if (
            1 < x - left <= 2 * (bottom - top)
            and abs(second[0] - left) <= 1
            and abs(third[0] - left) <= 1
        ):
            yield (left, right, x, bottom - top)


def has_first_line_indent(rows, left, right, column_examples):
    """Confirm a native first-line inset from the paragraph or its column peers."""
    if len(rows) < 2 or abs(rows[1][0] - left) > 1:
        return False
    first, top, bottom = rows[0]
    # A short inset relative to the line height is consistent with a paragraph
    # indent. A deeper inset can belong to a centered line or an illustration.
    if not 1 < first - left <= 2 * (bottom - top):
        return False
    # If only one continuation follows an inset, corroborate it with a longer
    # run in this page's column, including its width and source line height.
    starts = [index for index, row in enumerate(rows) if abs(row[0] - left) > 1]
    if any(abs(rows[index][0] - first) > 1 for index in starts):
        return False
    ends = [*starts[1:], len(rows)]
    shortest = min(end - start for start, end in zip(starts, ends))
    if shortest >= 3:
        return True
    return shortest == 2 and any(
        abs(col_left - left) <= 1
        and abs(col_right - right) <= 1
        and abs(x - first) <= 1
        and abs(height - (bottom - top)) <= 1
        for col_left, col_right, x, height in column_examples
    )
