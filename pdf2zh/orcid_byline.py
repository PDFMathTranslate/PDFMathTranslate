"""Identify compact author bylines from printed names and nearby ORCID badges."""

import re
from urllib.parse import unquote, urlsplit

import fitz


def orcid_from_uri(uri):
    try:
        parsed = urlsplit(uri)
        if parsed.scheme not in {"http", "https"} or parsed.hostname != "orcid.org":
            return None
    except (TypeError, ValueError):
        return None
    identifier = unquote(parsed.path).strip("/")
    if re.fullmatch(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", identifier, re.I):
        return identifier.upper()
    return None


def linked_author_pair(text, rect, page_rect, links):
    if not links or rect.y1 > page_rect.height * 0.45 or rect.height > 24:
        return False
    component = (
        r"(?:[A-ZÀ-Þ]\.|[A-ZÀ-Þ][A-Za-zÀ-ÿ’'-]+|van|von|de|der|den|da|di|del|du|la)"
    )
    name = component + r"(?:\s+" + component + r"){1,4}"
    if not re.fullmatch(
        name + r"\s+(?:and|&)\s+" + name + r"\s*[*∗†‡]?", " ".join(text.split())
    ):
        return False
    identifiers = set()
    for link in links:
        if link.get("kind") != fitz.LINK_URI:
            continue
        identifier = orcid_from_uri(link.get("uri"))
        if not identifier:
            continue
        badge = fitz.Rect(link["from"])
        if (
            0 < badge.width <= 24
            and 0 < badge.height <= 18
            and rect.x0 <= badge.x0 <= rect.x1 + 3
            and (badge & fitz.Rect(badge.x0, rect.y0, badge.x1, rect.y1)).height
            >= badge.height / 2
        ):
            identifiers.add(identifier)
    return len(identifiers) >= 2
