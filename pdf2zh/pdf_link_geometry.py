"""Native link quadrilaterals and clipping to a displayed PDF panel."""

import math

import fitz


def read_quads(annotation, rect, transform):
    """Read valid QuadPoints in their authored order, or use the PDF Rect fallback."""
    try:
        array = annotation.pdf_dict_gets("QuadPoints")
        length = array.pdf_array_len()
        if not length or length % 8:
            return None
        values = []
        for index in range(length):
            value = array.pdf_array_get(index)
            if not value.pdf_is_number():
                return None
            values.append(value.pdf_to_real())
    except fitz.mupdf.FzErrorBase:
        return None
    points = [fitz.Point(x, y) for x, y in zip(values[::2], values[1::2], strict=True)]
    if not all(_inside(point, rect) for point in points):
        return None
    displayed = [point * transform for point in points]
    if not all(
        math.isfinite(point.x) and math.isfinite(point.y) for point in displayed
    ):
        return None
    return tuple(
        tuple(displayed[index : index + 4]) for index in range(0, len(displayed), 4)
    )


def _inside(point, rect):
    return rect.x0 <= point.x <= rect.x1 and rect.y0 <= point.y <= rect.y1


def place_quads(quads, offset, rect):
    """Keep intact vertices and clip only hotspots that cross a panel edge."""
    if quads is None:
        return None
    placed = []
    for quad in quads:
        points = tuple(point + offset for point in quad)
        if all(_inside(point, rect) for point in points):
            placed.append(points)
        else:
            placed.extend(_clip_quad(points, rect))
    return tuple(placed)


def _clip_quad(points, rect):
    xs = sorted({point.x for point in points})
    ys = sorted({point.y for point in points})
    if xs[-1] <= rect.x0 or xs[0] >= rect.x1 or ys[-1] <= rect.y0 or ys[0] >= rect.y1:
        return ()
    if len(xs) == len(ys) == 2 and len({tuple(point) for point in points}) == 4:
        return (
            tuple(
                fitz.Point(
                    min(max(point.x, rect.x0), rect.x1),
                    min(max(point.y, rect.y0), rect.y1),
                )
                for point in points
            ),
        )

    polygon = list(points)
    # A Z-ordered quad crosses itself. Preserve the authored perimeter
    # for both convex and concave quads where it is already well-defined.
    if _crosses(polygon):
        center = sum(points, fitz.Point(0, 0)) / 4
        polygon.sort(key=lambda p: math.atan2(p.y - center.y, p.x - center.x))
    area = _turn(*polygon[:3]) + _turn(polygon[0], *polygon[2:])
    if not area:
        return ()
    if area > 0:
        polygon.reverse()
    for index, point in enumerate(polygon):
        if _turn(polygon[index - 1], point, polygon[(index + 1) % 4]) > 0:
            # Split a concave quad at its inward corner before clipping.
            corners = polygon[index:] + polygon[:index]
            return (
                *_clip_convex(corners[:3], rect),
                *_clip_convex([corners[0], *corners[2:]], rect),
            )
    return _clip_convex(polygon, rect)


def _turn(a, b, c):
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)


def _crosses(polygon):
    for index in range(2):
        a, b, c, d = polygon[index:] + polygon[:index]
        if _turn(a, b, c) * _turn(a, b, d) < 0 and _turn(c, d, a) * _turn(c, d, b) < 0:
            return True
    return False


def _clip_convex(polygon, rect):
    for axis, bound, sign in (
        (0, rect.x0, 1),
        (0, rect.x1, -1),
        (1, rect.y0, 1),
        (1, rect.y1, -1),
    ):
        polygon = _clip_edge(polygon, axis, bound, sign)
        if len(polygon) < 3:
            return ()

    polygon = list({tuple(point): point for point in polygon}.values())
    polygon = [
        point
        for index, point in enumerate(polygon)
        if _turn(polygon[index - 1], point, polygon[(index + 1) % len(polygon)])
    ]
    if len(polygon) < 3:
        return ()
    if len(polygon) == 4:
        return (tuple(polygon),)
    # A crop can leave a triangle or a polygon with more than four corners.
    # Split it into quads along the edge midpoints and an interior point.
    center = sum(polygon, fitz.Point(0, 0)) / len(polygon)
    return tuple(
        (
            point,
            (point + polygon[(index + 1) % len(polygon)]) / 2,
            center,
            (polygon[index - 1] + point) / 2,
        )
        for index, point in enumerate(polygon)
    )


def _clip_edge(polygon, axis, bound, sign):
    clipped = []
    previous = polygon[-1]
    for point in polygon:
        previous_distance = sign * (previous[axis] - bound)
        distance = sign * (point[axis] - bound)
        if (previous_distance < 0 < distance) or (distance < 0 < previous_distance):
            fraction = previous_distance / (previous_distance - distance)
            other = 1 - axis
            crossing = [bound, bound]
            crossing[other] = previous[other] + fraction * (
                point[other] - previous[other]
            )
            clipped.append(fitz.Point(*crossing))
        if distance >= 0:
            clipped.append(point)
        previous = point
    return clipped
