"""Retry translation with a distinct representation of protected inline codes."""

from collections import Counter
import re
import unicodedata

from pdf2zh.term_library import TOKEN, normalize_protected_tokens

_BRACKETED_NUMBER = re.compile(r"[\[［]\s*([0-9０-９]+)\s*[\]］]")


def inline_code_counts(text):
    return Counter(TOKEN.findall(normalize_protected_tokens(text)))


def retry_inline_codes(source, translate, *, whole_names=False):
    """Restore each opaque code only if its alternate identifier round-trips."""
    source = normalize_protected_tokens(source)
    tokens = TOKEN.findall(source)
    if not tokens or len(tokens) >= 1000:
        return None
    pattern = TOKEN
    if whole_names:
        # Keep a capitalized word intact when its embedded accent or symbol
        # is represented by one or more native PDF formula placeholders.
        name = r"(?<![\w-])[A-Z][a-z]+(?:\{v\d+\}[a-z]+)+(?![\w-])"
        if not re.search(name, source):
            return None
        pattern = re.compile(f"{name}|{TOKEN.pattern}")
    normalized = unicodedata.normalize("NFKC", source)
    prefix = next((str(n) for n in range(890, 900) if str(n) not in normalized), None)
    if prefix is None:
        return None

    identifiers = {
        f"{prefix}{index:03d}": match.group()
        for index, match in enumerate(pattern.finditer(source), 1)
    }
    entries = iter(identifiers)
    alternate_source = pattern.sub(lambda _: f"[{next(entries)}]", source)
    result = translate(alternate_source)
    if not isinstance(result, str) or not result.strip():
        return None

    seen = []

    def restore(match):
        identifier = unicodedata.normalize("NFKC", match[1])
        if identifier not in identifiers:
            return match[0]
        seen.append(identifier)
        return identifiers[identifier]

    decoded = _BRACKETED_NUMBER.sub(restore, normalize_protected_tokens(result))
    # Reject duplicates, movement between codes, and any unparsed alias.
    if (
        seen != list(identifiers)
        or TOKEN.findall(decoded) != tokens
        or prefix in unicodedata.normalize("NFKC", decoded)
    ):
        return None
    return decoded
