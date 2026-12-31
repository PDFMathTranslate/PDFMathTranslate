"""Prepare reader-upright BabelDOC pages without losing the source page frame."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import fitz

from pdf2zh.retain_geometry import choose_rotation_work_pages, make_rotation_work_copy


@dataclass(frozen=True)
class BabelRotationWork:
    source: Path
    input_file: Path
    pages: frozenset[int]
    links: dict[int, list[dict]]


def _has_visible_vector_text(page):
    """Check that a page has visible glyphs and no page-sized scan image."""
    bounds = page.rect * page.derotation_matrix
    if any(
        (fitz.Rect(image["bbox"]) & bounds).get_area() >= bounds.get_area() * 0.75
        for image in page.get_image_info()
    ):
        return False
    return (
        sum(
            1
            for span in page.get_texttrace()
            if span["type"] in (0, 1) and span["opacity"] > 0
            for char in span["chars"]
            if 0 < char[0] <= 0x10FFFF
            and not chr(char[0]).isspace()
            and bounds.intersects(fitz.Rect(char[3]))
        )
        >= 32
    )


@contextmanager
def babeldoc_rotation_work(source, pages=None):
    """Normalize selected vector text pages that are upright in the PDF viewer."""
    with fitz.open(source) as document:
        candidates = choose_rotation_work_pages(document)
        if pages is not None:
            candidates.intersection_update(pages)
        selected = frozenset(
            index for index in candidates if _has_visible_vector_text(document[index])
        )
        links = {index: document[index].get_links() for index in selected}
    if not selected:
        yield None
        return

    source = Path(source).resolve()
    with TemporaryDirectory(prefix="babeldoc-rotation-") as directory:
        work = Path(directory) / source.name
        make_rotation_work_copy(
            source, work, display_pages=selected, keep_other_rotations=True
        )
        yield BabelRotationWork(source, work, selected, links)


def rotation_scanned_page_detector(original, pages):
    """Keep the original scan detector on pages without verified visible text."""

    class RotationScannedPageDetector(original):
        @staticmethod
        def detect_page_is_scanned(page, pdf):
            if page.page_number in pages:
                return False
            return original.detect_page_is_scanned(page, pdf)

    return RotationScannedPageDetector
