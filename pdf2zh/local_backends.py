"""BabelDOC adapter for the local single-file and batch UI."""

import asyncio
from collections import defaultdict
from contextlib import contextmanager
import os
from pathlib import Path
import re
from string import Template
from threading import RLock
from urllib.parse import unquote, urlsplit

from pdf2zh.orcid_byline import linked_author_pair, orcid_from_uri as _orcid_from_uri
from pdf2zh.babeldoc_formula import protect_function_equations
from pdf2zh.babeldoc_running_header import (
    capture_repeated_header_characters,
    expand_repeated_header_lines,
    repeated_running_header_slots,
)

_BABELDOC_LOCK = RLock()
_DOI_PATTERN = re.compile(r"10\.\d{4,9}/[^\s?#]+", re.IGNORECASE)
_CITATION_FOOTER_PATTERN = re.compile(
    r"(?:(?P<left>\d{1,6})\s*\|\s*)?"
    r"(?P<journal>[^|,\d]{3,80}),\s*(?P<year>(?:19|20)\d{2}),\s*"
    r"(?P<volume>\d{1,5}),\s*(?P<first>\d{1,6})\s*[-–—]\s*(?P<last>\d{1,6})"
    r"(?:\s*\|\s*(?P<right>\d{1,6}))?"
)
_BYLINE_PAGE_FRACTION = 0.45
_BYLINE_CLUSTER_MAX_HEIGHT_PT = 45
_BYLINE_ROW_BASELINE_TOLERANCE_PT = 3
_BYLINE_ROW_GLYPH_GAP_PT = 18
_ORCID_LINK_MAX_WIDTH_PT = 24
_ORCID_LINK_MAX_HEIGHT_PT = 18
_FIGURE_CAPTION_PREFIX = re.compile(
    r"^\s*(?:fig(?:ure)?\.?\s+\d+[A-Z]?|table\s+\d+[A-Z]?)\b", re.I
)


def _doi_from_uri(uri):
    """Return the DOI only for a DOI resolver annotation with a valid path."""
    try:
        parsed = urlsplit(uri)
    except (TypeError, ValueError):
        return None
    if parsed.hostname not in {"doi.org", "dx.doi.org"}:
        return None
    doi = unquote(parsed.path).lstrip("/")
    if not _DOI_PATTERN.fullmatch(doi):
        return None
    return doi.casefold()


def _citation_footer_key(text, page_number):
    match = _CITATION_FOOTER_PATTERN.fullmatch(text)
    if not match or bool(match["left"]) == bool(match["right"]):
        return None
    printed_page = int(match["left"] or match["right"])
    if not int(match["first"]) <= printed_page <= int(match["last"]):
        return None
    return (
        match["journal"].casefold(),
        match["year"],
        match["volume"],
        match["first"],
        match["last"],
        printed_page - page_number,
    )


def _publication_identifier_rectangles(source, *, link_overrides=None):
    """Preserve printed DOI labels and repeated citation footers at source positions."""
    import fitz

    rectangles = defaultdict(list)
    footers = defaultdict(list)
    link_overrides = link_overrides or {}
    with fitz.open(source) as document:
        for page_number, page in enumerate(document):
            if page.rotation:
                continue
            links = (
                link_overrides[page_number]
                if page_number in link_overrides
                else page.get_links()
            )
            doi_links = [
                (link, doi)
                for link in links
                if (doi := _doi_from_uri(link.get("uri"))) is not None
            ]
            words = page.get_text("words", sort=True)
            boxes = []
            for link, doi in doi_links:
                link_box = fitz.Rect(link["from"])
                if link_box.is_empty or not link_box.is_valid:
                    continue
                visible_label = "".join(
                    word[4]
                    for word in words
                    if link_box.intersects(fitz.Rect(word[:4]))
                )
                normalized_label = "".join(visible_label.split()).casefold()
                if normalized_label != doi and _doi_from_uri(visible_label) != doi:
                    continue
                boxes.append(link_box)

            lines = {}
            for word in words:
                lines.setdefault(tuple(word[5:7]), []).append(word)
            # BabelDOC's glyph boxes have a bottom-left origin inside the crop.
            glyph_coordinates = fitz.Matrix(1, 0, 0, -1, 0, page.rect.height)
            for line in lines.values():
                if len(line) != 1:
                    if min(word[1] for word in line) >= 0.92 * page.rect.height:
                        key = _citation_footer_key(
                            " ".join(word[4] for word in line), page_number
                        )
                        if key:
                            footer = fitz.Rect(
                                min(word[0] for word in line),
                                min(word[1] for word in line),
                                max(word[2] for word in line),
                                max(word[3] for word in line),
                            )
                            if footer.height <= 18:
                                footers[key].append(
                                    (page_number, tuple(footer * glyph_coordinates))
                                )
                    continue
                word = line[0]
                label = word[4]
                is_doi_url = label.lower().startswith(
                    ("https://", "http://")
                ) and _doi_from_uri(label)
                if not (_DOI_PATTERN.fullmatch(label) or is_doi_url):
                    continue
                word_box = fitz.Rect(word[:4])
                if not any(box.intersects(word_box) for box in boxes):
                    boxes.append(word_box)

            if boxes:
                rectangles[page_number].extend(
                    tuple(box * glyph_coordinates) for box in boxes
                )
    for matches in footers.values():
        pages = {page_number for page_number, _ in matches}
        if len(pages) >= 3 and len(matches) == len(pages):
            for page_number, box in matches:
                rectangles[page_number].append(box)
    return {page: tuple(boxes) for page, boxes in rectangles.items()}


def _orcid_byline_rectangles(source, *, link_overrides=None):
    """Find compact byline lines tied to multiple ORCID link destinations."""
    import fitz

    protected_lines = {}
    link_overrides = link_overrides or {}
    with fitz.open(source) as document:
        for page_number, page in enumerate(document):
            if page.rotation or page.rect.height <= 0:
                continue
            if page.rect.width <= 0:
                continue

            orcid_links = []
            links = (
                link_overrides[page_number]
                if page_number in link_overrides
                else page.get_links()
            )
            for link in links:
                identifier = _orcid_from_uri(link.get("uri"))
                if not identifier:
                    continue
                link_box = fitz.Rect(link["from"])
                if (
                    link_box.is_empty
                    or not link_box.is_valid
                    or link_box.width > _ORCID_LINK_MAX_WIDTH_PT
                    or link_box.height > _ORCID_LINK_MAX_HEIGHT_PT
                ):
                    continue
                orcid_links.append((identifier, link_box))
            if not orcid_links:
                continue

            text_lines = []
            for block in page.get_text(
                "dict",
                flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES,
                sort=True,
            ).get("blocks", []):
                if block.get("type") != 0:
                    continue
                box = fitz.Rect(block["bbox"])
                text = " ".join(
                    span["text"] for line in block["lines"] for span in line["spans"]
                )
                if linked_author_pair(text, box, page.rect, links):
                    glyph_box = box * fitz.Matrix(1, 0, 0, -1, 0, page.rect.height)
                    protected_lines.setdefault(page_number, []).append(tuple(glyph_box))
                for line in block.get("lines", []):
                    x0, y0, x1, y1 = line["bbox"]
                    if y0 >= page.rect.height * _BYLINE_PAGE_FRACTION:
                        continue
                    identifiers = {
                        identifier
                        for identifier, link_box in orcid_links
                        if link_box.intersects(fitz.Rect(line["bbox"]))
                    }
                    text_lines.append((x0, y0, x1, y1, identifiers))

            # PDF text extraction may split a visual byline row into separate
            # text lines when superscripts or link annotations use another
            # baseline. Rejoin fragments with nearly identical centers while
            # keeping the linked text's horizontal anchor separate from nearby
            # metadata such as a received date.
            rows = []
            for x0, y0, x1, y1, identifiers in sorted(
                text_lines, key=lambda item: ((item[1] + item[3]) / 2, item[0])
            ):
                center_y = (y0 + y1) / 2
                row = min(
                    (
                        row
                        for row in rows
                        if abs(row["center_y"] - center_y)
                        <= _BYLINE_ROW_BASELINE_TOLERANCE_PT
                    ),
                    key=lambda candidate: abs(candidate["center_y"] - center_y),
                    default=None,
                )
                if row is None:
                    rows.append(
                        {
                            "x0": x0,
                            "y0": y0,
                            "x1": x1,
                            "y1": y1,
                            "center_y": center_y,
                            "line_count": 1,
                            "identifiers": set(identifiers),
                            "segments": [(x0, y0, x1, y1, identifiers)],
                        }
                    )
                    continue
                row["x0"] = min(row["x0"], x0)
                row["y0"] = min(row["y0"], y0)
                row["x1"] = max(row["x1"], x1)
                row["y1"] = max(row["y1"], y1)
                row["center_y"] = (row["center_y"] * row["line_count"] + center_y) / (
                    row["line_count"] + 1
                )
                row["line_count"] += 1
                row["identifiers"].update(identifiers)
                row["segments"].append((x0, y0, x1, y1, identifiers))

            candidate_rows = []
            for row in rows:
                linked_segments = [segment for segment in row["segments"] if segment[4]]
                row["link_x0"] = min(
                    (segment[0] for segment in linked_segments), default=None
                )
                if len(row["identifiers"]) >= 2:
                    candidate_rows.append(row)

            for row in candidate_rows:
                cluster = [
                    other
                    for other in candidate_rows
                    if abs(other["link_x0"] - row["link_x0"]) <= 12
                    and abs(other["center_y"] - row["center_y"])
                    <= _BYLINE_CLUSTER_MAX_HEIGHT_PT
                ]
                if len(cluster) < 2:
                    continue

                selected = {
                    index for index, segment in enumerate(row["segments"]) if segment[4]
                }
                while True:
                    selected_segments = [row["segments"][index] for index in selected]
                    selected_x0 = min(segment[0] for segment in selected_segments)
                    selected_x1 = max(segment[2] for segment in selected_segments)
                    additions = {
                        index
                        for index, segment in enumerate(row["segments"])
                        if index not in selected
                        and max(selected_x0 - segment[2], segment[0] - selected_x1, 0)
                        <= _BYLINE_ROW_GLYPH_GAP_PT
                    }
                    if not additions:
                        break
                    selected.update(additions)

                selected_segments = [row["segments"][index] for index in selected]
                x0 = min(segment[0] for segment in selected_segments)
                y0 = min(segment[1] for segment in selected_segments)
                x1 = max(segment[2] for segment in selected_segments)
                y1 = max(segment[3] for segment in selected_segments)
                line_box = fitz.Rect(x0, y0, x1, y1)
                line_box *= fitz.Matrix(1, 0, 0, -1, 0, page.rect.height)
                protected_lines.setdefault(page_number, []).append(
                    (line_box.x0, line_box.y0, line_box.x1, line_box.y1)
                )

    return {
        page: tuple(dict.fromkeys(lines)) for page, lines in protected_lines.items()
    }


def _char_intersects_regions(char, rectangles):
    visual_bbox = getattr(char, "visual_bbox", None)
    char_box = getattr(visual_bbox, "box", None)
    if char_box is None:
        return False

    char_area = (char_box.x2 - char_box.x) * (char_box.y2 - char_box.y)
    for x0, y0, x1, y1 in rectangles:
        width = min(char_box.x2, x1) - max(char_box.x, x0)
        height = min(char_box.y2, y1) - max(char_box.y, y0)
        if width > 0 and height > 0 and width * height >= char_area * 0.5:
            return True
    return False


def _page_graphics_state_creator(original):
    class PageGraphicsStateCreator(original):
        def on_page_start(self):
            super().on_page_start()
            super().on_new_stream()

        def on_new_stream(self):
            # A page's Contents array is one instruction sequence. Resetting
            # the glyph style at every stream drops inherited color spaces.
            # Forms have their own resource scope and a saved parent style.
            if self.xobj_stack:
                super().on_new_stream()

    return PageGraphicsStateCreator


@contextmanager
def babeldoc_layout_compatibility(source, *, rotation=None, layers=None):
    """Scope local BabelDOC layout shims to one source PDF translation."""
    import babeldoc.high_level as high_level
    from pdf2zh.babeldoc_export import source_preserving_pdf_creator
    from pdf2zh.babeldoc_rotation import rotation_scanned_page_detector

    link_overrides = rotation.links if rotation else None
    protected_links = _publication_identifier_rectangles(
        source, link_overrides=link_overrides
    )
    header_slots = repeated_running_header_slots(source)

    with _BABELDOC_LOCK:
        original_creator = high_level.ILCreater
        original_styles = high_level.StylesAndFormulas
        original_finder = high_level.ParagraphFinder
        original_writer = getattr(high_level, "PDFCreater", None)
        original_typesetting = high_level.Typesetting
        original_detector = high_level.DetectScannedFile
        adapt_writer = all(
            hasattr(original_writer, method)
            for method in (
                "create_side_by_side_dual_pdf",
                "save_pdf_with_timeout",
            )
        )
        try:
            high_level.ILCreater = _page_graphics_state_creator(original_creator)
            high_level.StylesAndFormulas = _unicode_space_parser(original_styles)
            finder = _specific_layout_finder(
                original_finder,
                source=source,
                protected_links=protected_links,
                protected_author_lines=_orcid_byline_rectangles(
                    source, link_overrides=link_overrides
                ),
            )
            if header_slots:
                finder = capture_repeated_header_characters(finder, header_slots)
            high_level.ParagraphFinder = finder
            if adapt_writer:
                high_level.PDFCreater = source_preserving_pdf_creator(
                    original_writer, rotation=rotation, layers=layers
                )
            if rotation:
                high_level.DetectScannedFile = rotation_scanned_page_detector(
                    original_detector, rotation.pages
                )
            typesetting = original_typesetting
            if header_slots:
                typesetting = _running_header_typesetting(typesetting, header_slots)
            high_level.Typesetting = _centered_caption_typesetting(typesetting)
            yield
        finally:
            high_level.ILCreater = original_creator
            high_level.StylesAndFormulas = original_styles
            high_level.ParagraphFinder = original_finder
            if adapt_writer:
                high_level.PDFCreater = original_writer
            if rotation:
                high_level.DetectScannedFile = original_detector
            high_level.Typesetting = original_typesetting


def _running_header_typesetting(original, slots_by_page):
    class RunningHeaderTypesetting(original):
        def render_page(self, page):
            slots = slots_by_page.get(page.page_number)
            if slots:
                expand_repeated_header_lines(
                    page,
                    slots,
                    lambda paragraph, box, slot: self._fits_one_line(
                        page, paragraph, box, slot
                    ),
                )
            return super().render_page(page)

        def _fits_one_line(self, page, paragraph, box, slot):
            if any(
                composition.pdf_formula
                for composition in paragraph.pdf_paragraph_composition
            ):
                return False
            fonts = {font.font_id: font for font in page.pdf_font}
            for font_id, font in self.font_mapper.fontid2font.items():
                fonts[font_id] = font
            for xobject in page.pdf_xobject:
                fonts[xobject.xobj_id] = {font.font_id: font for font in page.pdf_font}
                fonts[xobject.xobj_id].update(
                    {font.font_id: font for font in xobject.pdf_font}
                )
            units = self.create_typesetting_units(paragraph, fonts)
            if not units or all(unit.can_passthrough for unit in units):
                return False
            laid_out, fits = self._layout_typesetting_units(
                units, box, 1.0, 1.0, paragraph, use_english_line_break=True
            )
            baselines = {
                round(unit.box.y, 2) for unit in laid_out if unit.box is not None
            }
            page_height = page.cropbox.box.y2 - page.cropbox.box.y
            within_header_band = all(
                unit.box.x2 <= slot.right + 0.1
                and page_height - unit.box.y <= slot.divider_y - 1.0
                for unit in laid_out
            )
            return fits and len(baselines) == 1 and within_header_band

    return RunningHeaderTypesetting


def _emit_babel_progress(progress, event):
    """Keep the native weighted fraction and expose its actual stage counters."""
    if progress is None:
        return
    stage_name = event.get("stage")
    detail = getattr(progress, "detail", None)
    if stage_name and callable(detail):
        names = {
            "Parse PDF and Create IR": ("parse", "解析 PDF"),
            "Detect Scanned File": ("parse", "检查文字层"),
            "Parse Page Layout": ("parse", "解析页面版式"),
            "Parse Table": ("parse", "识别表格"),
            "Parse Paragraphs": ("parse", "识别段落"),
            "Parse Formulas and Styles": ("parse", "保护公式与样式"),
            "Translate Paragraphs": ("translate", "翻译段落"),
            "Typesetting": ("render", "排版译文"),
            "Add Fonts": ("render", "添加字体"),
            "Generate drawing instructions": ("render", "生成绘制指令"),
            "Subset font": ("export", "整理字体"),
            "Save PDF": ("export", "保存 PDF"),
        }
        stage, label = names.get(stage_name, ("parse", str(stage_name)))
        detail(
            stage=stage,
            completed=event.get("stage_current", 0),
            total=event.get("stage_total", 0),
            message=f"BabelDOC：{label}",
        )
    if "overall_progress" in event:
        progress(min(1, event["overall_progress"] / 100))


def _unicode_space_parser(original):
    """Normalize spaces and retain compact equations before BabelDOC splits glyphs."""

    class UnicodeSpaceParser(original):
        def process_page(self, page):
            for paragraph in page.pdf_paragraph:
                for composition in paragraph.pdf_paragraph_composition:
                    line = composition.pdf_line
                    if line:
                        for char in line.pdf_character:
                            if char.char_unicode and char.char_unicode.isspace():
                                char.char_unicode = " "
                protect_function_equations(self, paragraph)
            return super().process_page(page)

        def is_formulas_start_char(self, char):
            if char and char.isspace():
                return False
            return super().is_formulas_start_char(char)

    return UnicodeSpaceParser


def _specific_layout_finder(
    original, protected_links=None, protected_author_lines=None, *, source=None
):
    """Prefer a tight same-role layout box when it covers a character well.

    BabelDOC 0.2.33 ranks same-role boxes by the area intersecting a character.
    A duplicate column-sized box can therefore tie with a tight text box, or win
    when the glyph slightly exceeds the tight box. A change of layout ID within
    the line can then split it into separate paragraphs.
    """
    from babeldoc.document_il.utils.layout_helper import Layout
    from pdf2zh.babeldoc_references import reference_entries
    from pdf2zh.babeldoc_numbered_rows import attach_list_headings, source_list
    from pdf2zh.babeldoc_body_rows import attach_body_rows
    from pdf2zh.babeldoc_baseline import body_baseline_anchor
    from pdf2zh.babeldoc_indent import source_column_indents, source_indented_line
    from pdf2zh.babeldoc_title import centered_title_source_anchor
    from pdf2zh.babeldoc_line_repair import merge_adjacent_uppercase_word_fragments

    protected_links = protected_links or {}
    protected_author_lines = protected_author_lines or {}

    class SpecificLayoutFinder(original):
        def process_page(self, page):
            result = super().process_page(page)
            page.pdf_paragraph = merge_adjacent_uppercase_word_fragments(
                page.pdf_paragraph
            )
            attach_body_rows(page, source)
            column_examples = source_column_indents(page.pdf_paragraph)
            for paragraph in page.pdf_paragraph:
                if entries := reference_entries(paragraph):
                    paragraph._pdfmath_reference_entries = entries
                if (numbered := source_list(paragraph, page, source)) is not None:
                    paragraph._pdfmath_numbered_rows = numbered
                if (baseline := body_baseline_anchor(paragraph)) is not None:
                    paragraph._pdfmath_body_baseline = baseline
                if (
                    first_line := source_indented_line(paragraph, column_examples)
                ) is not None:
                    paragraph._pdfmath_source_indented_line = first_line
                title_anchor = centered_title_source_anchor(paragraph, page)
                if title_anchor is not None:
                    paragraph._pdfmath_centered_title_anchor = title_anchor
                anchor = _centered_caption_anchor(paragraph, page)
                if anchor is not None:
                    center_x, max_width = anchor
                    paragraph._pdfmath_centered_caption_x = center_x
                    paragraph._pdfmath_centered_caption_max_width = max_width
            attach_list_headings(page, source)
            return result

        def get_layout(self, char, page, *args, **kwargs):
            page_number = getattr(page, "page_number", None)
            if _char_intersects_regions(
                char,
                (
                    *protected_links.get(page_number, ()),
                    *protected_author_lines.get(page_number, ()),
                ),
            ):
                return None

            selected_layout = super().get_layout(char, page, *args, **kwargs)
            if selected_layout is None:
                return None

            visual_bbox = getattr(char, "visual_bbox", None)
            char_box = getattr(visual_bbox, "box", None)
            if char_box is None:
                return selected_layout

            char_area = (char_box.x2 - char_box.x) * (char_box.y2 - char_box.y)
            selected_box = next(
                (
                    candidate.box
                    for candidate in page.page_layout
                    if candidate.id == selected_layout.id
                    and candidate.class_name == selected_layout.name
                ),
                None,
            )
            if selected_box is None:
                return selected_layout

            best_area = (selected_box.x2 - selected_box.x) * (
                selected_box.y2 - selected_box.y
            )
            best_layout = selected_layout
            for layout in page.page_layout:
                if layout.class_name != selected_layout.name:
                    continue

                box = layout.box
                if not (
                    selected_box.x <= box.x
                    and selected_box.y <= box.y
                    and selected_box.x2 >= box.x2
                    and selected_box.y2 >= box.y2
                ):
                    continue
                intersection_width = min(char_box.x2, box.x2) - max(char_box.x, box.x)
                intersection_height = min(char_box.y2, box.y2) - max(char_box.y, box.y)
                if intersection_width <= 0 or intersection_height <= 0:
                    continue

                intersection_area = intersection_width * intersection_height
                if intersection_area < char_area * 0.5:
                    continue

                layout_area = (box.x2 - box.x) * (box.y2 - box.y)
                if layout_area >= best_area:
                    continue

                best_area = layout_area
                best_layout = layout

            if best_layout is selected_layout:
                return selected_layout
            return Layout(best_layout.id, best_layout.class_name)

    return SpecificLayoutFinder


def _centered_caption_anchor(paragraph, page):
    """Return the graphic center for a centered, single-line caption."""
    label = str(getattr(paragraph, "layout_label", "") or "").lower()
    label = label.replace(" ", "_")
    if label not in {"figure_caption", "table_caption"}:
        return None

    compositions = getattr(paragraph, "pdf_paragraph_composition", ())
    lines = [
        item.pdf_line
        for item in compositions
        if getattr(item, "pdf_line", None) is not None
    ]
    if len(lines) != 1 or any(
        getattr(item, "pdf_formula", None) is not None for item in compositions
    ):
        return None

    line = lines[0]
    characters = getattr(line, "pdf_character", ())
    text = "".join(getattr(char, "char_unicode", "") or "" for char in characters)
    if not _FIGURE_CAPTION_PREFIX.match(text):
        return None

    line_box = getattr(line, "box", None) or getattr(paragraph, "box", None)
    if line_box is None:
        return None
    line_width = line_box.x2 - line_box.x
    line_center = (line_box.x + line_box.x2) / 2
    candidates = [
        figure.box
        for figure in getattr(page, "pdf_figure", ())
        if getattr(figure, "box", None) is not None
    ]
    candidates.extend(
        layout.box
        for layout in getattr(page, "page_layout", ())
        if str(getattr(layout, "class_name", "")).lower() in {"figure", "table"}
        and getattr(layout, "box", None) is not None
    )

    eligible = []
    for box in candidates:
        width = box.x2 - box.x
        center = (box.x + box.x2) / 2
        if width <= line_width or abs(center - line_center) > 5:
            continue
        if box.y >= line_box.y2:
            gap = box.y - line_box.y2
        elif line_box.y >= box.y2:
            gap = line_box.y - box.y2
        else:
            gap = 0
        if gap <= 24:
            eligible.append((abs(center - line_center), gap, center, width))

    if not eligible:
        return None
    _, _, center_x, max_width = min(eligible)
    return center_x, max_width


def _coverage_aware_font_lookup(mapper, recovered):
    """Keep BabelDOC's font order, then try its embedded fallback fonts by glyph."""
    lookup = mapper.map_in_type

    def map_in_type(bold, italic, monospaced, serif, char_unicode, font_type):
        font = lookup(bold, italic, monospaced, serif, char_unicode, font_type)
        if font is not None or font_type != "fallback":
            return font
        # BabelDOC 0.2.33 uses the filename to infer serif style. A fallback
        # face such as GoNotoKurrent can cover the glyph without that name.
        for candidate in mapper.type2font["fallback"]:
            if bool(candidate.is_bold) == bool(bold) and candidate.has_glyph(
                ord(char_unicode)
            ):
                recovered.add((char_unicode, id(candidate)))
                return candidate
        return None

    return map_in_type


def _centered_caption_typesetting(original):
    """Center rendered caption lines on their adjacent source figure or table."""
    from pdf2zh.babeldoc_references import typeset_references
    from pdf2zh.babeldoc_numbered_rows import typeset_list
    from pdf2zh.babeldoc_body_rows import typeset_body_rows
    from pdf2zh.babeldoc_baseline import restore_body_baseline
    from pdf2zh.babeldoc_indent import restore_indented_line
    from pdf2zh.babeldoc_title import center_translated_title

    class CenteredCaptionTypesetting(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._recovered_glyphs = set()
            mapper = getattr(self, "font_mapper", None)
            if mapper is not None:
                mapper.map_in_type = _coverage_aware_font_lookup(
                    mapper, self._recovered_glyphs
                )

        def _layout_typesetting_units(
            self,
            typesetting_units,
            box,
            scale,
            line_spacing,
            paragraph,
            *args,
            **kwargs,
        ):
            layout = super()._layout_typesetting_units
            placed, fits = layout(
                typesetting_units, box, scale, line_spacing, paragraph, *args, **kwargs
            )
            if (
                not fits
                or not getattr(paragraph, "_pdfmath_recovered_glyph", False)
                or line_spacing >= 1.7
                or not placed
            ):
                return placed, fits
            # The upstream fit loop reduces leading in steps of 0.1 em. On
            # a long column a single restored letter can trigger an extra line
            # and leave several lines' worth of white space below the text.
            height = box.y2 - box.y
            if (
                height < 12 * placed[0].height
                or placed[-1].box.y - box.y < placed[0].height
            ):
                return placed, fits
            low, high = line_spacing, min(1.7, line_spacing + 0.1)
            for _ in range(5):
                mid = (low + high) / 2
                trial, ok = layout(
                    typesetting_units, box, scale, mid, paragraph, *args, **kwargs
                )
                if ok:
                    placed, low = trial, mid
                else:
                    high = mid
            return placed, fits

        def retypeset(self, paragraph, page, typesetting_units, *args, **kwargs):
            if self._recovered_glyphs:
                paragraph._pdfmath_recovered_glyph = any(
                    (getattr(u, "unicode", None), id(getattr(u, "font", None)))
                    in self._recovered_glyphs
                    for u in typesetting_units
                )
            entries = getattr(paragraph, "_pdfmath_reference_entries", None)
            if entries and typeset_references(
                self, paragraph, page, typesetting_units, entries
            ):
                return
            numbered = getattr(paragraph, "_pdfmath_numbered_rows", None)
            if numbered and typeset_list(
                self, paragraph, page, typesetting_units, numbered
            ):
                return
            body = getattr(paragraph, "_pdfmath_body_rows", None)
            if body and typeset_body_rows(
                self, paragraph, page, typesetting_units, body
            ):
                return
            result = super().retypeset(
                paragraph, page, typesetting_units, *args, **kwargs
            )
            first_line = getattr(paragraph, "_pdfmath_source_indented_line", None)
            if first_line is not None:
                restore_indented_line(paragraph, page, first_line)
            baseline = getattr(paragraph, "_pdfmath_body_baseline", None)
            if baseline is not None:
                restore_body_baseline(paragraph, page, baseline)
            return result

        def render_paragraph(self, paragraph, page, fonts):
            result = super().render_paragraph(paragraph, page, fonts)
            title_anchor = getattr(paragraph, "_pdfmath_centered_title_anchor", None)
            if title_anchor is not None:
                center_translated_title(paragraph, page, title_anchor)
            center_x = getattr(paragraph, "_pdfmath_centered_caption_x", None)
            if center_x is None:
                return result
            max_width = getattr(paragraph, "_pdfmath_centered_caption_max_width", 0)

            characters = [
                composition.pdf_character
                for composition in paragraph.pdf_paragraph_composition
                if getattr(composition, "pdf_character", None) is not None
            ]
            lines = []
            for character in characters:
                box = getattr(character, "box", None)
                if box is None:
                    continue
                line = next((item for item in lines if abs(item[0] - box.y) <= 1), None)
                if line is None:
                    line = [box.y, []]
                    lines.append(line)
                line[1].append(character)

            for _, line_characters in lines:
                left = min(char.box.x for char in line_characters)
                right = max(char.box.x2 for char in line_characters)
                if right - left <= 0 or right - left > max_width:
                    continue
                shift = center_x - (left + right) / 2
                if abs(shift) < 0.05:
                    continue
                for character in line_characters:
                    character.box.x += shift
                    character.box.x2 += shift
                    visual = getattr(character, "visual_bbox", None)
                    if visual is not None and visual.box is not None:
                        visual.box.x += shift
                        visual.box.x2 += shift
            return result

    return CenteredCaptionTypesetting


def babeldoc_no_watermark_options():
    """Use BabelDOC's public no-watermark mode when the installed version has it."""
    try:
        from babeldoc.translation_config import WatermarkOutputMode
    except ImportError:
        return {}
    return {"watermark_output_mode": WatermarkOutputMode.NoWatermark}


def _install_hy_mt2_babeldoc_sentence_chunking(translator, *, literal_translate=None):
    """Retry paragraphs by sentence when Hy-MT2 damages a protected marker."""
    from collections import Counter
    from pdf2zh.inline_codes import retry_inline_codes
    from pdf2zh.term_library import (
        ProtectedTokenError,
        TOKEN,
        TOKEN_MISMATCH_MESSAGE,
        has_exact_literal_terms,
        normalize_protected_tokens,
    )

    original_do_translate = translator.do_translate

    def validate_markers(source, translated):
        source = normalize_protected_tokens(source)
        translated = normalize_protected_tokens(translated)
        source_markers = Counter(TOKEN.findall(source))
        translated_markers = Counter(TOKEN.findall(translated))
        if source_markers != translated_markers:
            raise ProtectedTokenError(TOKEN_MISMATCH_MESSAGE)
        return translated

    def validate_do_translate(text):
        try:
            return validate_markers(text, original_do_translate(text))
        except ProtectedTokenError:
            if len(text) <= 650:
                from pdf2zh.retain_quality import check_translation

                if literal_translate is not None:
                    retry = retry_inline_codes(
                        text, literal_translate, whole_names=True
                    )
                    if retry is not None:
                        _, terms, _ = translator.term_library.protect(
                            text, translator.lang_in, translator.lang_out
                        )
                        errors, _ = check_translation(text, retry, translator.lang_out)
                        if not errors and has_exact_literal_terms(retry, terms):
                            return retry

                # A formula can end with a space inside its native glyph run.
                # BabelDOC replaces that space with the formula, joining the
                # marker and the next English word in the model input.
                spaced = re.sub(r"(\{v\d+\})(?=[a-z]{2,}\b)", r"\1 ", text)
                if spaced != text:
                    try:
                        candidate = validate_markers(
                            text, original_do_translate(spaced)
                        )
                    except ProtectedTokenError:
                        pass
                    else:
                        errors, _ = check_translation(
                            text, candidate, getattr(translator, "lang_out", "zh")
                        )
                        if not errors:
                            return candidate

                retry = retry_inline_codes(text, original_do_translate)
                if retry is not None:
                    errors, _ = check_translation(
                        text, retry, getattr(translator, "lang_out", "zh")
                    )
                    if not errors:
                        return retry
            raise

    translator.do_translate = validate_do_translate
    original_translate = translator.translate
    translator.add_cache_impact_parameters(
        "babeldoc_sentence_chunking", "v4:inline-codes-and-citation-boundaries"
    )

    def translate(text, ignore_cache=False):
        def translate_checked(chunk):
            return validate_markers(
                chunk,
                original_translate(chunk, ignore_cache=ignore_cache),
            )

        if not isinstance(text, str):
            return translate_checked(text)

        from pdf2zh.retain_quality import sentence_chunks, split_complete_sentences

        if len(text) <= 900:
            try:
                return translate_checked(text)
            except ProtectedTokenError:
                chunks = sentence_chunks(text, limit=420, hard_limit=650)
                if len(chunks) <= 1:
                    chunks = split_complete_sentences(text)
                if len(chunks) <= 1:
                    raise
        else:
            chunks = sentence_chunks(text, limit=420, hard_limit=650)
            if len(chunks) <= 1:
                return translate_checked(text)

        translated_parts = []
        source_offset = 0
        for chunk in chunks:
            chunk_start = text.find(chunk, source_offset)
            if chunk_start < 0:
                raise RuntimeError(
                    "BabelDOC sentence chunk no longer matches its source"
                )
            translated_parts.append(text[source_offset:chunk_start])
            try:
                translated_parts.append(translate_checked(chunk))
            except ProtectedTokenError:
                # The original chunk retains every formula and term marker and
                # is intentionally returned without writing it to the cache.
                translated_parts.append(chunk)
            source_offset = chunk_start + len(chunk)
        translated_parts.append(text[source_offset:])
        return validate_markers(text, "".join(translated_parts))

    translator.translate = translate


def translate_babeldoc(
    source,
    output,
    translator_class,
    *,
    envs,
    lang_in,
    lang_out,
    pages=None,
    prompt="",
    threads=1,
    ignore_cache=False,
    vfont="",
    dual_layout="side_by_side",
    cancel_event=None,
    progress=None,
    term_library=None,
):
    # This entry point loads BabelDOC's own ONNX model instead of doclayout.py.
    # Disable the macOS telemetry uploader before ONNX Runtime is imported.
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    import onnxruntime

    onnxruntime.disable_telemetry_events()

    from babeldoc.high_level import init, async_translate
    from babeldoc.translation_config import TranslationConfig
    from babeldoc.docvision.doclayout import OnnxModel
    from pdf2zh.babeldoc_rotation import babeldoc_rotation_work
    from pdf2zh.pdf_optional_content import prepare_layer_source
    from tempfile import TemporaryDirectory

    init()
    translator = translator_class(
        lang_in,
        lang_out,
        "",
        envs=envs,
        prompt=Template(prompt) if prompt else None,
        ignore_cache=ignore_cache,
    )
    from pdf2zh.term_library import configure_translator, builtin_library
    from pdf2zh.hy_mt2 import is_hy_mt2

    # Translation-specialized Hy-MT2 cannot reliably round-trip dozens of rich
    # text tags. Plain paragraph mode still lets BabelDOC preserve PDF formulas.
    plain_text = is_hy_mt2(str(getattr(translator, "model", "")))
    literal_translate = translator.do_translate
    configure_translator(
        translator,
        builtin_library() if term_library is None else term_library,
        lang_in,
        lang_out,
        literal_retry_limit=420 if plain_text else 0,
    )
    translator.add_cache_impact_parameters("local_translation_prompt", prompt or "")
    translator.add_cache_impact_parameters("babeldoc_plain_text", plain_text)
    translator.add_cache_impact_parameters("babeldoc_unicode_space", 1)
    if plain_text:
        translator.get_formular_placeholder = lambda index: f"{{v{index}}}"
        translator.add_cache_impact_parameters("babeldoc_formula_placeholder", "v1")
        _install_hy_mt2_babeldoc_sentence_chunking(
            translator, literal_translate=literal_translate
        )

    async def run(config):
        main_task = asyncio.current_task()

        async def watch_cancel():
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    config.cancel_translation()
                    if main_task is not None and not main_task.done():
                        main_task.cancel()
                    return
                await asyncio.sleep(0.2)

        watcher = asyncio.create_task(watch_cancel())
        try:
            async for event in async_translate(config):
                if cancel_event is not None and cancel_event.is_set():
                    config.cancel_translation()
                    raise asyncio.CancelledError()
                _emit_babel_progress(progress, event)
                if event["type"] == "error":
                    raise RuntimeError(str(event.get("error", "BabelDOC 翻译失败")))
                if event["type"] == "finish":
                    result = event["translate_result"]
                    return {"mono": result.mono_pdf_path, "dual": result.dual_pdf_path}
            raise RuntimeError("BabelDOC 未返回译文")
        finally:
            watcher.cancel()
            try:
                await watcher
            except asyncio.CancelledError:
                pass

    # The library resolves its parser through this module-level class. Scope the
    # shim to this run and serialize BabelDOC calls while it is installed.
    pages = None if pages is None else tuple(pages)
    with (
        babeldoc_rotation_work(source, pages) as rotation,
        TemporaryDirectory(prefix="babeldoc-layers-") as work,
    ):
        work_source = rotation.input_file if rotation else source
        layers = prepare_layer_source(
            work_source,
            Path(work) / Path(work_source).name,
            protect_scopes=True,
        )
        if layers is not None:
            work_source = layers.working
        config = TranslationConfig(
            translator=translator,
            input_file=work_source,
            lang_in=lang_in,
            lang_out=lang_out,
            doc_layout_model=OnnxModel.load_available(),
            pages=",".join(str(p + 1) for p in pages) if pages is not None else None,
            output_dir=output,
            qps=max(1, int(threads)),
            use_rich_pbar=False,
            report_interval=0.2,
            formular_font_pattern=vfont or None,
            disable_rich_text_translate=plain_text,
            use_side_by_side_dual=dual_layout == "side_by_side",
            use_alternating_pages_dual=dual_layout == "alternating",
            **babeldoc_no_watermark_options(),
        )
        with babeldoc_layout_compatibility(
            work_source, rotation=rotation, layers=layers
        ):
            return asyncio.run(run(config))
