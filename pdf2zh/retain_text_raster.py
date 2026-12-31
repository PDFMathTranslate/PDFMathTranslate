"""Validate the last antialiased pixels along a verified white mask."""

import fitz

_MAX_EDGE_ANTIALIAS_DELTA = 6


def _is_mask_edge_whitening(original, edited):
    return all(
        new_v >= old_v
        and (new_v - old_v) <= (_MAX_EDGE_ANTIALIAS_DELTA * new_v + 254) // 255
        for old_v, new_v in zip(original, edited)
    )


def _white_mask_edge_only(before, after, covers):
    if before.irect != after.irect or before.n != after.n:
        return False
    old, new = before.samples, after.samples
    changed = False
    for offset in range(0, len(old), before.n):
        original = old[offset : offset + before.n]
        edited = new[offset : offset + before.n]
        if original == edited:
            continue
        changed = True
        if not _is_mask_edge_whitening(original, edited):
            return False
        y, x = divmod(offset // before.n, before.width)
        x += before.x
        y += before.y
        if not any(_pixel_crosses_edge(x, y, mask) for mask in covers):
            return False
    return changed


def _pixel_crosses_edge(x, y, mask):
    horizontal = x < mask.x1 and x + 1 > mask.x0
    vertical = y < mask.y1 and y + 1 > mask.y0
    return (
        horizontal
        and (y <= mask.y0 <= y + 1 or y <= mask.y1 <= y + 1)
        or vertical
        and (x <= mask.x0 <= x + 1 or x <= mask.x1 <= x + 1)
    )


def only_mask_edge_antialias(before_path, after_path, page_index, cover_bboxes):
    """Allow near-white or composited foreground 1x edge antialias whitening if 2x and 3x are exact."""
    with fitz.open(before_path) as before, fitz.open(after_path) as after:
        original, edited = before[page_index], after[page_index]
        covers = [fitz.Rect(bbox) * original.rotation_matrix for bbox in cover_bboxes]
        if not _white_mask_edge_only(
            original.get_pixmap(alpha=False), edited.get_pixmap(alpha=False), covers
        ):
            return False
        for scale in (2, 3):
            matrix = fitz.Matrix(scale, scale)
            a = original.get_pixmap(matrix=matrix, alpha=False)
            b = edited.get_pixmap(matrix=matrix, alpha=False)
            if a.irect != b.irect or a.n != b.n or a.samples != b.samples:
                return False
    return True
