"""Offline, immutable and request-scoped English/Simplified-Chinese glossaries."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache, cached_property
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata

VERSION = "term-library-1"
DOMAINS = {"biomedical": "生物医药", "chemistry": "化学 / 纳米材料", "ai": "人工智能"}
DEFAULT_DOMAINS = tuple(DOMAINS)
TOKEN = re.compile(r"\{v\d+\}")
_PLACEHOLDER_VARIANT = re.compile(r"[\{｛]\s*[vVｖＶ]\s*([0-9０-９]+)\s*[\}｝]")
TOKEN_MISMATCH_MESSAGE = "术语或公式保护标记丢失/重复，译文未保存"
DATA_PATH = Path(__file__).with_name("data") / "scientific_terms.json"


class ProtectedTokenError(ValueError):
    """A translator changed a protected formula or terminology marker."""


def normalize_protected_tokens(text):
    """Normalize only marker spelling, leaving all other translated text intact."""

    def normalize(match):
        index = unicodedata.normalize("NFKC", match.group(1))
        return "{v" + index + "}"

    return _PLACEHOLDER_VARIANT.sub(normalize, text)


def normalized(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().casefold()


def supports_direction(lang_in="en", lang_out="zh"):
    return str(lang_in).casefold() in {"en", "english"} and str(
        lang_out
    ).casefold().replace("_", "-") in {
        "zh",
        "zh-cn",
        "zh-hans",
        "简体中文",
        "simplified chinese",
    }


def _text(value, label, maximum):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= maximum:
        raise ValueError(f"{label} 必须是 1–{maximum} 字符的文本")
    value = value.strip()
    if any(unicodedata.category(c) in {"Cc", "Cf"} for c in value) or re.search(
        r"\{\s*v\s*\d+\s*\}|</?b\d+>", value
    ):
        raise ValueError(f"{label} 含控制字符或翻译占位符")
    return value


@dataclass(frozen=True)
class Term:
    source: str
    target: str
    domain: str = "custom"
    status: str = "approved"
    reference: str = ""
    origin: str = "user"
    case_sensitive: bool = False
    aliases: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "source", _text(self.source, "source", 120))
        object.__setattr__(self, "target", _text(self.target, "target", 160))
        if self.status not in {"approved", "curated", "candidate"} or not isinstance(
            self.case_sensitive, bool
        ):
            raise ValueError("术语状态或大小写规则无效")
        if not isinstance(self.aliases, (list, tuple)):
            raise ValueError("aliases 必须是数组")
        object.__setattr__(
            self, "aliases", tuple(_text(a, "alias", 120) for a in self.aliases)
        )

    @classmethod
    def from_row(cls, row):
        if not isinstance(row, dict):
            raise ValueError("每条术语必须是对象")
        status = row.get("status") or "approved"
        if status not in {"approved", "curated", "candidate"}:
            raise ValueError("status 应为 approved、curated 或 candidate")
        sensitive = row.get("case_sensitive", False)
        if isinstance(sensitive, str) and sensitive.casefold() in {
            "true",
            "false",
            "0",
            "1",
            "",
        }:
            sensitive = sensitive.casefold() in {"true", "1"}
        if not isinstance(sensitive, bool):
            raise ValueError("case_sensitive 必须是布尔值")
        aliases = row.get("aliases", ()) or ()
        if not isinstance(aliases, (list, tuple)):
            raise ValueError("aliases 必须是数组")
        return cls(
            _text(row.get("source"), "source", 120),
            _text(row.get("target"), "target", 160),
            _text(row.get("domain") or "custom", "domain", 80),
            status,
            str(row.get("reference") or ""),
            str(row.get("origin") or "user"),
            sensitive,
            tuple(_text(a, "alias", 120) for a in aliases),
        )

    def record(self):
        return {**self.__dict__, "aliases": list(self.aliases)}


@lru_cache(maxsize=20000)
def _term_pattern(source, case_sensitive):
    source = unicodedata.normalize("NFKC", source)
    # Han characters can border an embedded English term; identifier chars
    # (including Greek, digits and underscore) cannot.
    word = r"[^\W\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebef]"
    body = r"\s+".join(re.escape(p) for p in source.split())
    return re.compile(
        r"(?<!" + word + r")" + body + r"(?!" + word + r")",
        0 if case_sensitive else re.I,
    )


def _matching_view(text):
    pieces = []
    boundaries = {0: 0}
    length = 0
    for index, char in enumerate(text):
        piece = unicodedata.normalize("NFKC", char)
        pieces.append(piece)
        length += len(piece)
        boundaries[length] = index + 1
    return "".join(pieces), boundaries


def term_spans(text, source, case_sensitive=False, *, _view=None, _protected=None):
    """Normalize only the matching view, retaining original PDF offsets."""
    view, boundaries = _view if _view is not None else _matching_view(text)
    pattern = _term_pattern(source, case_sensitive)
    anchors = (
        _protected
        if _protected is not None
        else [(m.start(), m.end()) for m in re.finditer(r"\{v\d+\}|</?b\d+>", text)]
    )
    return [
        (boundaries[m.start()], boundaries[m.end()])
        for m in pattern.finditer(view)
        if m.start() in boundaries
        and m.end() in boundaries
        and not any(
            boundaries[m.start()] < b and boundaries[m.end()] > a for a, b in anchors
        )
    ]


@dataclass(frozen=True)
class TermLibrary:
    entries: tuple = ()

    def __post_init__(self):
        if not all(isinstance(t, Term) for t in self.entries):
            raise ValueError("术语库需由 Term 对象构成")
        object.__setattr__(self, "entries", tuple(self.entries))

    @cached_property
    def fingerprint(self):
        data = {"version": VERSION, "entries": [t.record() for t in self.entries]}
        return hashlib.sha256(
            json.dumps(data, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()

    def merged(self, other):
        # Later custom entries override matching source spellings without
        # mutating a process-wide dictionary or another concurrent request.
        replaced = {normalized(surface) for surface, _ in other.surfaces()}
        return TermLibrary(
            tuple(t for t in self.entries if normalized(t.source) not in replaced)
            + other.entries
        )

    def surfaces(self):
        terms = {}
        for term in self.entries:
            if term.status == "candidate":
                continue
            for surface in (term.source, *term.aliases):
                terms[(normalized(surface), term.case_sensitive)] = (surface, term)
        return tuple(terms.values())

    def matches(self, text, lang_in="en", lang_out="zh"):
        if not supports_direction(lang_in, lang_out):
            return []
        candidates = []
        view = _matching_view(text)
        anchors = [
            (m.start(), m.end()) for m in re.finditer(r"\{v\d+\}|</?b\d+>", text)
        ]
        for surface, term in reversed(self.surfaces()):
            for start, end in term_spans(
                text, surface, term.case_sensitive, _view=view, _protected=anchors
            ):
                candidates.append((start, end, term))
        candidates.sort(key=lambda m: (-(m[1] - m[0]), m[0]))
        chosen = []
        for start, end, term in candidates:
            if any(start < b and end > a for a, b, _ in chosen):
                continue
            chosen.append((start, end, term))
        return [
            {
                "source": text[a:b],
                "target": t.target,
                "start": a,
                "end": b,
                "domain": t.domain,
                "status": t.status,
                "reference": t.reference,
                "origin": t.origin,
            }
            for a, b, t in sorted(chosen, key=lambda m: m[0])
        ]

    def protect(self, text, lang_in="en", lang_out="zh"):
        used = set(TOKEN.findall(text))
        mapping = {}
        original = {}
        parts = []
        cursor = 0
        for match in self.matches(text, lang_in, lang_out):
            number = 1
            while f"{{v{number}}}" in used:
                number += 1
            token = f"{{v{number}}}"
            used.add(token)
            mapping[token] = match["target"]
            original[token] = match["source"]
            parts.extend((text[cursor : match["start"]], token))
            cursor = match["end"]
        parts.append(text[cursor:])
        return "".join(parts), mapping, original

    def report(self, text, lang_in="en", lang_out="zh"):
        rows = []
        seen = set()
        for match in self.matches(text, lang_in, lang_out):
            key = (normalized(match["source"]), match["target"])
            if key not in seen:
                rows.append(
                    {k: v for k, v in match.items() if k not in {"start", "end"}}
                )
                seen.add(key)
        return {
            "version": VERSION,
            "fingerprint": self.fingerprint,
            "direction": [lang_in, lang_out],
            "supported_direction": supports_direction(lang_in, lang_out),
            "terms": rows,
        }


def load_library(path):
    path = Path(path)
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("术语文件超过 8 MiB；请先筛选专业词条，勿直接导入整部通用词典")
    if path.suffix.casefold() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            if (
                "source_language" in data or "target_language" in data
            ) and not supports_direction(
                data.get("source_language", "en"), data.get("target_language", "zh")
            ):
                raise ValueError("当前术语库只支持英语 → 简体中文")
            data = data.get("entries", data.get("terms", data))
        if isinstance(data, dict):
            data = [{"source": s, "target": t} for s, t in data.items()]
        if not isinstance(data, list):
            raise ValueError("JSON 应为 entries / terms 数组或原文到译文的对象")
    elif path.suffix.casefold() in {".csv", ".tsv"}:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(
                stream, delimiter="\t" if path.suffix.casefold() == ".tsv" else ","
            )
            data = list(reader)
        if {"word", "translation"} <= set(reader.fieldnames or []):
            # ECDICT definitions can contain several senses. They are useful
            # for lookup but must be reviewed into source/target rows before use.
            data = [
                {
                    "source": r["word"],
                    "target": (
                        r["translation"].replace("\\n", "；").replace("\n", "；")
                        if isinstance(r["translation"], str)
                        else None
                    ),
                    "status": "candidate",
                    "origin": "ECDICT",
                    "reference": "https://github.com/skywind3000/ECDICT",
                }
                for r in data
            ]
    else:
        raise ValueError("术语文件需为 JSON、CSV 或 TSV")
    if len(data) > 10000:
        raise ValueError("术语文件最多 10000 条；请按领域筛选")
    entries = []
    seen = {}
    for number, row in enumerate(data, 1):
        try:
            term = Term.from_row(row)
            for source in (term.source, *term.aliases):
                key = (normalized(source), term.case_sensitive)
                if key in seen and seen[key] != term.target:
                    raise ValueError(f"重复原文存在冲突译法：{source}")
                seen[key] = term.target
            entries.append(term)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"术语文件第 {number} 条：{exc}") from exc
    return TermLibrary(tuple(entries))


@lru_cache(maxsize=8)
def _builtin(domains):
    unknown = set(domains) - set(DOMAINS)
    if unknown:
        raise ValueError("未知术语领域：" + ", ".join(sorted(unknown)))
    all_terms = load_library(DATA_PATH)
    return TermLibrary(tuple(t for t in all_terms.entries if t.domain in domains))


def builtin_library(domains=None):
    return _builtin(tuple(sorted(DEFAULT_DOMAINS if domains is None else domains)))


def resolve_library(domains=None, custom_path=None):
    library = builtin_library(domains)
    return library.merged(load_library(custom_path)) if custom_path else library


def library_from_spec(spec):
    snapshot = spec.get("term_library")
    if snapshot is None:
        return None  # Old documents keep their original protection contract.
    library = TermLibrary(tuple(Term.from_row(row) for row in snapshot["entries"]))
    if (
        snapshot.get("version") != VERSION
        or snapshot.get("fingerprint") != library.fingerprint
    ):
        raise ValueError("文档术语库快照已变化，请重新翻译或恢复原始快照")
    return library


def has_exact_literal_terms(text, mapping):
    spans = []
    for term, expected in Counter(mapping.values()).items():
        occurrences = term_spans(text, term, case_sensitive=True)
        if len(occurrences) != expected:
            return False
        spans.extend(occurrences)
    ordered = sorted(spans)
    return all(end <= start for (_, end), (start, _) in zip(ordered, ordered[1:]))


def configure_translator(
    translator, library, lang_in="en", lang_out="zh", *, literal_retry_limit=0
):
    """Protect only chosen terms, then restore after the actual translator call."""
    if getattr(translator, "_term_library_configured", False):
        raise ValueError("该翻译器已绑定术语库；请为新任务创建独立实例")
    translator._term_library_configured = True
    if not supports_direction(lang_in, lang_out):
        library = TermLibrary()
    translator.term_library = library
    translator.add_cache_impact_parameters("term_library", library.fingerprint)
    if literal_retry_limit:
        translator.add_cache_impact_parameters(
            "literal_term_retry_limit", literal_retry_limit
        )
    raw = translator.do_translate

    def translate(text):
        prepared, mapping, _ = library.protect(text, lang_in, lang_out)
        result = raw(prepared)
        if not mapping:
            return result
        result = normalize_protected_tokens(result)
        observed = Counter(TOKEN.findall(result))
        if Counter(TOKEN.findall(prepared)) == observed:
            return TOKEN.sub(lambda m: mapping.get(m.group(), m.group()), result)
        source_markers = Counter(TOKEN.findall(normalize_protected_tokens(text)))
        if (
            len(text) <= literal_retry_limit
            and Counter(
                {
                    token: count
                    for token, count in observed.items()
                    if token not in mapping
                }
            )
            == source_markers
        ):
            # Supply the real terms so a glossary-aware model can translate the
            # complete sentence. Verify each term and every source marker.
            retry = normalize_protected_tokens(raw(text))
            if Counter(
                TOKEN.findall(retry)
            ) == source_markers and has_exact_literal_terms(retry, mapping):
                return retry
        raise ProtectedTokenError(TOKEN_MISMATCH_MESSAGE)

    translator.do_translate = translate
    return translator


def main(argv=None):
    parser = argparse.ArgumentParser(description="本地专业术语库：查询、校验及导出")
    parser.add_argument("action", choices=["search", "validate", "export"])
    parser.add_argument("value", nargs="?", default="")
    parser.add_argument("--domains", default=",".join(DEFAULT_DOMAINS))
    parser.add_argument("--custom")
    args = parser.parse_args(argv)
    library = resolve_library([d for d in args.domains.split(",") if d], args.custom)
    if args.action == "search":
        key = normalized(args.value)
        result = [
            t.record()
            for t in library.entries
            if key in normalized(t.source + " " + t.target)
        ]
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.action == "validate":
        if not args.value:
            parser.error("validate 需提供文件路径")
        selected = load_library(args.value)
        print(
            json.dumps(
                {
                    "entries": len(selected.entries),
                    "active": sum(t.status != "candidate" for t in selected.entries),
                    "fingerprint": selected.fingerprint,
                },
                ensure_ascii=False,
            )
        )
    else:
        if not args.value:
            parser.error("export 需提供输出路径")
        target = Path(args.value)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                {"version": VERSION, "entries": [t.record() for t in library.entries]},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"已导出 {len(library.entries)} 条术语：{target}")


if __name__ == "__main__":
    main()
