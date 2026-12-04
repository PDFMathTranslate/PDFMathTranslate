"""Read local PDF destinations and map them into composed page coordinates."""

import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import fitz

_MODE_ARGS = {
    "XYZ": 3,
    "FitR": 4,
    "Fit": 0,
    "FitB": 0,
    "FitH": 1,
    "FitBH": 1,
    "FitV": 1,
    "FitBV": 1,
}
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")
_NAMED_PAGE_ACTIONS = {"FirstPage", "PrevPage", "NextPage", "LastPage"}


def pdf_number(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("PDF destination contains a non-finite number")
    return format(value, ".6f").rstrip("0").rstrip(".") or "0"


def _valid_destination(mode, values):
    return (
        mode in _MODE_ARGS
        and len(values) == _MODE_ARGS[mode]
        and all(
            (value == "null" and mode != "FitR")
            or (_NUMBER.fullmatch(value) and math.isfinite(float(value)))
            for value in values
        )
    )


class LocalDestinations:
    def __init__(self, document):
        self.pages = {
            document.page_xref(index): index for index in range(len(document))
        }
        self.pdf = fitz.mupdf.pdf_document_from_fz_document(document)

    def read(self, xref):
        """Read a local /Dest or /GoTo, including the raw array behind a name."""
        if not isinstance(xref, int) or xref <= 0:
            return None, None
        try:
            return self._read(fitz.mupdf.pdf_load_object(self.pdf, xref))
        except fitz.mupdf.FzErrorBase:
            return None, None

    def _read(self, obj):
        mupdf = fitz.mupdf
        destination = obj.pdf_dict_gets("Dest")
        if destination.pdf_is_null():
            action = obj.pdf_dict_gets("A")
            if action.pdf_dict_gets("S").pdf_to_name() != "GoTo":
                return None, None
            destination = action.pdf_dict_gets("D")
        if destination.pdf_is_name() or destination.pdf_is_string():
            destination = mupdf.pdf_lookup_dest(self.pdf, destination)
        if destination.pdf_is_dict():
            destination = destination.pdf_dict_gets("D")
        if not destination.pdf_is_array() or destination.pdf_array_len() < 2:
            return None, None
        page = destination.pdf_array_get(0)
        index = self.pages.get(page.pdf_to_num()) if page.pdf_is_indirect() else None
        if index is None and page.pdf_is_int():
            number = page.pdf_to_int()
            if 0 <= number < len(self.pages):
                index = number
        if index is None:
            return None, None

        # Keep the producer's numeric operands and explicit nulls. resolve_names
        # converts null to 0, which changes the meaning of a destination.
        buffer = mupdf.fz_new_buffer(128)
        output = mupdf.FzOutput(buffer)
        mupdf.pdf_print_obj(output, destination, 1, 0)
        output.fz_close_output()
        raw = mupdf.fz_buffer_extract(buffer).decode("utf-8")
        tokens = raw[raw.find("/") :].rstrip("] \n\r").split()
        if not tokens:
            return None, None
        mode, *values = tokens
        return (
            (index, " ".join(tokens))
            if _valid_destination(mode[1:], values)
            else (None, None)
        )

    def link(self, xref):
        """Return the native action, local page index, operand and flags."""
        if not isinstance(xref, int) or xref <= 0:
            return None
        try:
            obj = fitz.mupdf.pdf_load_object(self.pdf, xref)
            index, suffix = self._read(obj)
            flags = obj.pdf_dict_gets("F").pdf_to_int()
            if suffix is not None:
                return "GoTo", index, suffix, flags
            action = obj.pdf_dict_gets("A")
            kind = action.pdf_dict_gets("S").pdf_to_name()
            if kind == "Named":
                name = action.pdf_dict_gets("N").pdf_to_name()
                if name in _NAMED_PAGE_ACTIONS:
                    return kind, None, name, flags
            if kind == "URI":
                uri = action.pdf_dict_gets("URI")
                if uri.pdf_is_string():
                    return kind, None, uri.pdf_to_text_string(), flags
        except fitz.mupdf.FzErrorBase:
            pass
        return None


def native_to_display(page):
    """Map PDF user space into the cropped, rotated top-left viewer space."""
    mupdf = fitz.mupdf
    pdf_page = mupdf.pdf_page_from_fz_page(page.this)
    matrix = mupdf.FzMatrix()
    mupdf.pdf_page_transform(pdf_page, mupdf.FzRect(), matrix)
    return fitz.Matrix(matrix.a, matrix.b, matrix.c, matrix.d, matrix.e, matrix.f)


def _rectangle_suffix(rect):
    return "/FitR " + " ".join(pdf_number(value) for value in rect)


def map_destination(suffix, source_page, target_page, offset):
    """Position a destination in its source or translated panel."""
    mode, *values = suffix.split()
    to_target = ~native_to_display(target_page)
    transform = (
        native_to_display(source_page) * fitz.Matrix(1, 0, 0, 1, *offset) * to_target
    )

    if mode == "/Fit":
        return _rectangle_suffix((source_page.rect + (*offset, *offset)) * to_target)
    if mode == "/XYZ":
        x, y, zoom = values
        # The mapping is a quarter-turn plus translation. An unspecified
        # source axis must remain unspecified on its corresponding output axis.
        swap = abs(transform.b) > abs(transform.a)
        output_x = y if swap else x
        output_y = x if swap else y
        point = (
            fitz.Point(0 if x == "null" else float(x), 0 if y == "null" else float(y))
            * transform
        )
        left = "null" if output_x == "null" else pdf_number(point.x)
        top = "null" if output_y == "null" else pdf_number(point.y)
        return f"/XYZ {left} {top} {zoom}"
    if mode == "/FitR":
        x0, y0, x1, y1 = map(float, values)
        if (
            transform.a > 0
            and transform.d > 0
            and abs(transform.b) < 1e-6
            and abs(transform.c) < 1e-6
        ):
            # Preserve rectangle operand order for documents that use a
            # reversed pair of edges.
            a = fitz.Point(x0, y0) * transform
            b = fitz.Point(x1, y1) * transform
            return _rectangle_suffix((a.x, a.y, b.x, b.y))
        return _rectangle_suffix(fitz.Rect(x0, y0, x1, y1).normalize() * transform)
    if not values:
        return suffix
    horizontal = mode.endswith("H")
    swap = abs(transform.b) > abs(transform.a)
    if swap:
        mode = mode[:-1] + ("V" if horizontal else "H")
    if values[0] == "null":
        return f"{mode} null"
    coordinate = float(values[0])
    point = fitz.Point(0, coordinate) if horizontal else fitz.Point(coordinate, 0)
    point *= transform
    return f"{mode} {pdf_number(point.y if mode.endswith('H') else point.x)}"


def has_destination_names(document):
    catalog = document.pdf_catalog()
    return any(
        document.xref_get_key(catalog, key)[0] != "null"
        for key in ("Names/Dests", "Dests")
    )


def restore_destination_names(source_path, output_path):
    """Rebind source destination names to the corresponding output pages."""
    with fitz.open(source_path) as document:
        if not has_destination_names(document):
            return False

    import pikepdf

    output_path = Path(output_path)
    with pikepdf.open(source_path) as source, pikepdf.open(output_path) as target:
        if len(source.pages) != len(target.pages):
            raise ValueError(
                "named destinations require matching source and output page counts"
            )
        source_indices = {
            page.obj.objgen: index for index, page in enumerate(source.pages)
        }

        def copy_entries(original, output):
            changed = False
            for name, value in original.items():
                destination = (
                    value.get("/D") if isinstance(value, pikepdf.Dictionary) else value
                )
                if not isinstance(destination, pikepdf.Array) or len(destination) < 2:
                    continue
                page = destination[0]
                index = source_indices.get(getattr(page, "objgen", (0, 0)))
                if (
                    index is None
                    and type(page) is int
                    and 0 <= page < len(source.pages)
                ):
                    index = page
                if index is None:
                    continue
                mode = str(destination[1])
                values = list(destination)[2:]
                if not mode.startswith("/") or not _valid_destination(
                    mode[1:],
                    ["null" if value is None else str(value) for value in values],
                ):
                    continue
                array = pikepdf.Array(
                    [target.pages[index].obj, pikepdf.Name(mode), *values]
                )
                current = output.get(name)
                if isinstance(current, pikepdf.Dictionary):
                    current = current.get("/D")
                if current != array:
                    output[name] = array
                    changed = True
            return changed

        changed = False
        original_tree = source.Root.get("/Names", {}).get("/Dests")
        if original_tree is not None:
            names = target.Root.get("/Names", pikepdf.Dictionary())
            tree = (
                pikepdf.NameTree(names.Dests)
                if "/Dests" in names
                else pikepdf.NameTree.new(target)
            )
            if copy_entries(pikepdf.NameTree(original_tree), tree):
                names.Dests = tree.obj
                target.Root.Names = names
                changed = True
        if "/Dests" in source.Root:
            legacy = target.Root.get("/Dests", pikepdf.Dictionary())
            if copy_entries(source.Root.Dests, legacy):
                target.Root.Dests = legacy
                changed = True
        if not changed:
            return False
        with TemporaryDirectory(
            prefix="pdf2zh-destinations-", dir=output_path.parent
        ) as directory:
            staged = Path(directory) / output_path.name
            target.save(staged, compress_streams=False)
            staged.replace(output_path)
        return True
