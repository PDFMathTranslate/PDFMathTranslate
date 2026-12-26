"""Deterministic protection and bounded checks for local paper translation.

These checks verify structure and source invariants, not semantic equivalence.
"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from pdf2zh.hy_mt2 import ACADEMIC_TERMS
from pdf2zh.inline_codes import inline_code_counts, retry_inline_codes
from pdf2zh.retain_invariants import (
    NUMBER,
    numeric_text,
    numeric_values,
    numeric_unit_pairs,
    chinese_quantity_values,
    formula_surface_errors,
    CHEMICAL_CHARGE,
)

VERSION = "retain-quality-audit-35"
# Keep checked translation cache namespaces stable while current validators
# revalidate every cached proof before reuse.
CACHE_NAMESPACE = "retain-quality-audit-4"
QUALITY_PROOF_REVISION = "retain-quality-proof-5"
TOKEN = re.compile(r"\{v\d+\}")
_STANDALONE_LINK = re.compile(
    r"(?i)^(?:(?:https?://)?(?:www\.)?(?:[a-z0-9-]+\.)+[a-z]{2,}(?::\d+)?(?:/[^\s]*)?|10\.\d{4,9}/[^\s]+)$"
)
_ABBREVIATION_BEFORE_PERIOD = re.compile(
    r"(?i:(?:\bfigs?|\beqs?|\bdr|\bprof|\bmrs?|\bms|\bet\s+al|"
    r"\be\.\s*g|\bi\.\s*e|\brefs?|\bvol|\bno))$"
)
_SENTENCE_BREAK = re.compile(r"[.!?;](?:(?:\{v\d+\})+\s*|\s+)")
_SENTENCE_START_AFTER_INITIAL = frozenset(
    {
        "a",
        "about",
        "additionally",
        "also",
        "although",
        "an",
        "and",
        "as",
        "because",
        "both",
        "by",
        "consequently",
        "currently",
        "finally",
        "first",
        "for",
        "further",
        "furthermore",
        "here",
        "however",
        "in",
        "indeed",
        "instead",
        "it",
        "its",
        "lastly",
        "meanwhile",
        "moreover",
        "most",
        "next",
        "no",
        "notably",
        "now",
        "on",
        "our",
        "overall",
        "previously",
        "rather",
        "recently",
        "results",
        "second",
        "similarly",
        "since",
        "some",
        "such",
        "subsequently",
        "then",
        "there",
        "therefore",
        "the",
        "these",
        "they",
        "this",
        "those",
        "thus",
        "to",
        "today",
        "we",
        "when",
        "whereas",
        "while",
        "yet",
    }
)


def _is_safe_sentence_boundary(text, punctuation_index):
    if text[punctuation_index] != ".":
        return True
    prefix = text[max(0, punctuation_index - 24) : punctuation_index]
    if _ABBREVIATION_BEFORE_PERIOD.search(prefix):
        return False
    suffix = text[punctuation_index + 1 :]
    if (re.search(r"\be$", prefix, re.I) and re.match(r"\s*g\.", suffix, re.I)) or (
        re.search(r"\bi$", prefix, re.I) and re.match(r"\s*e\.", suffix, re.I)
    ):
        return False
    # A single capital is often a model/condition label ("Model A. The next
    # experiment ..."), but an initial before a surname is not a sentence end.
    # Use the right-hand word to distinguish the common cases instead of
    # treating every capital letter before a period as an abbreviation.
    initial = re.search(r"\b[A-Z]$", prefix)
    if initial:
        following = re.match(
            r"\s+(?:[A-Z]\.\s+)*((?:(?:van|von|de|der|den|del|da|dos|du|la|le)\s+)*)([A-Z][a-z]+)\b",
            suffix,
        )
        following_word = following.group(2) if following else ""
        if following_word and (
            following.group(1)
            or following_word.casefold() not in _SENTENCE_START_AFTER_INITIAL
        ):
            return False
    # Do not split an OCR-spaced decimal such as "0. 5" at its decimal point.
    following_number = re.match(r"\s+(\d+)", suffix)
    if prefix and prefix[-1].isdigit() and following_number:
        # Papers can repeat a named compound's number at the start of the
        # next sentence, as in "peptide 61. 61 showed increased activity".
        label = re.search(r"\b(?:peptide|compound)\s+(\d+)$", prefix, re.I)
        return bool(
            label
            and label[1] == following_number[1]
            and re.match(r"\s+[A-Za-z]", suffix[following_number.end() :])
        )
    return True


_SOURCE_NEGATION = re.compile(
    r"\b(?:not(?!\s+only\b)|no(?!\.\s*\d)|never|without|neither|nor|none|cannot)\b|"
    r"\b(?:ca|could|do|does|did|is|are|was|were|has|have|had|wo|would|sha|should|must)n[\x27\u2019]t\b|"
    r"\bnon[-\s]+[A-Za-z]+\b|"
    r"\bun(?:bound|known|available|able|treated|detected|responsive|successful)\b",
    re.I,
)
_TARGET_NEGATION = re.compile(
    r"不(?!同|仅|断)|无(?!限)|未|没有|并非|非\s*(?!常|凡|但|得)[\u4e00-\u9fffA-Za-z]+|勿|缺乏|禁止"
)
_SOURCE_ADDITIVE = re.compile(r"\bnot\s+only\b", re.I)
_TARGET_ADDITIVE = re.compile(r"(?:不仅|不但|不光|不止).{0,180}(?:而且|还|也|更)", re.S)
_SOURCE_PREVENTION = re.compile(
    r"\b(?:prevent(?:s|ed|ing)?|avoid(?:s|ed|ing)?)\b", re.I
)
_TARGET_PREVENTION = re.compile(r"防止|预防|避免|阻止|阻碍|防范")
_SOURCE_EXCLUSIVE_CONDITION = re.compile(r"\bonly\s+(?:when|if)\b", re.I)
_TARGET_EXCLUSIVE_CONDITION = re.compile(
    r"只有.{0,180}才|仅当|仅在.{0,180}(?:时|情况下).{0,20}才", re.S
)
_SOURCE_TENTATIVE = re.compile(
    r"\b(?:may|might|uncertain|preliminary|probably)\b", re.I
)
_TARGET_TENTATIVE = re.compile(
    r"可能|或许|尚|初步|不确定|也许|大概|推测|有望|(?:可|可以)(?:用于|用来|被|考虑|进一步)"
)


def _prevention_sentence_count(text):
    # "does not prevent" is a negated prevention claim, not a requirement to
    # insert an affirmative Chinese prevention phrase. Keep its ordinary
    # negation check instead. Other ambiguous negations retain human review.
    affirmative = re.sub(
        r"\b(?:not|never|cannot|can\s+not)\s+(?:(?!only\b)\w+ly\s+)?"
        r"(?:prevent(?:s|ed|ing)?|avoid(?:s|ed|ing)?)\b",
        "",
        text,
        flags=re.I,
    )
    return _negated_sentence_count(affirmative, _SOURCE_PREVENTION)


_INCUBATION_CONDITION_PATTERNS = (
    re.compile(
        r"\bincubat\w*\s+(?:for|during)\s+"
        r"(?P<duration>\d+(?:\.\d+)?)\s*(?P<duration_unit>days?|d|minutes?|mins?|min|hours?|hrs?|hr|h)\s+"
        r"(?:at|under)\s+(?P<temperature>[+\-−]?\d+(?:\.\d+)?)\s*°\s*C",
        re.I,
    ),
    re.compile(
        r"\bincubat\w*\s+(?:at|under)\s+"
        r"(?P<temperature>[+\-−]?\d+(?:\.\d+)?)\s*°\s*C\s+"
        r"(?:for|during)\s+(?P<duration>\d+(?:\.\d+)?)\s*"
        r"(?P<duration_unit>days?|d|minutes?|mins?|min|hours?|hrs?|hr|h)",
        re.I,
    ),
)


def _sentences_for_negation_review(text):
    """Split likely sentence ends so unrelated negation cannot mask a loss."""
    sentences, start = [], 0
    for index, char in enumerate(text):
        if char not in ".!?。！？":
            continue
        if char == ".":
            if (
                index
                and index + 1 < len(text)
                and text[index - 1].isdigit()
                and text[index + 1].isdigit()
            ):
                continue  # decimal or section number
            if not _is_safe_sentence_boundary(text, index):
                continue
        end = index + 1
        while end < len(text) and text[end] in "\"'”’)]}":
            end += 1
        if char in ".!?" and end < len(text) and not text[end].isspace():
            # Superscript reference numbers can follow punctuation without a space.
            citation = re.match(r"\d+(?:\s*[,;–—-]\s*\d+)*(?=\s)", text[end:])
            if citation:
                end += citation.end()
            else:
                continue
        sentence = text[start:end].strip()
        if sentence:
            sentences.append(sentence)
        start = end
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _negated_sentence_count(text, pattern):
    return sum(
        bool(pattern.search(sentence))
        for sentence in _sentences_for_negation_review(text)
    )


def _missing_sentence_signal(source, target, source_pattern, target_pattern):
    """Flag a lost cue even when another sentence supplies a replacement.

    Equal sentence counts allow a conservative ordered comparison. Merged or
    split translations retain the existing aggregate check; these are review
    signals, never proof of semantic equivalence or grounds for auto-correction.
    """
    source_sentences = _sentences_for_negation_review(source)
    target_sentences = _sentences_for_negation_review(target)
    if len(source_sentences) != len(target_sentences):
        return False
    return any(
        source_pattern.search(original) and not target_pattern.search(translated)
        for original, translated in zip(source_sentences, target_sentences)
    )


TRUSTED_TERMS = {
    **ACADEMIC_TERMS,
    "dl-3-n-butylphthalide": "丁苯酞（dl-3-n-butylphthalide）",
    "3-n-butylphthalide": "丁苯酞（3-n-butylphthalide）",
    "edaravone dexborneol": "依达拉奉右莰醇",
    "Gentiana macrophylla Pall.": "Gentiana macrophylla Pall.",
    "synthetic lethality": "合成致死",
    "scaled dot-product attention": "缩放点积注意力",
    "dot product attention without scaling": "未缩放的点积注意力",
    "multi-head attention": "多头注意力",
    "attention function": "注意力函数",
    "additive attention": "加性注意力",
    "constituency parsing": "成分句法分析",
    "attention mechanism": "注意力机制",
    "pyroptosis": "细胞焦亡",
    "ischemic stroke": "缺血性卒中",
    "hydrothermal": "水热",
}
TERM_SOURCES = {
    "butylphthalide": "https://meshb-prev.nlm.nih.gov/record/ui?ui=C027125",
    "Chinese drug names": "https://www.nhsa.gov.cn/attach/Ypsn2024/YPSN202400162/YPSN202400162.pdf",
    "attention": "https://arxiv.org/abs/1706.03762",
    "pyroptosis": "https://www.cas.cn/syky/202311/t20231116_4985901.shtml",
    "ischemic stroke": "https://www.nhc.gov.cn/cms-search/downFiles/5683726a96d341dba9aa8090ed2f0734.pdf",
    "novobiocin": "https://www.cpcc.ac.cn/compound.html?activeagainst=Gram-&page=2",
    "run-off transcription": "https://patents.google.com/patent/CN101203245A/zh",
    "molecular tether": "https://www.researching.cn/ArticlePdf/m00001/2023/50/15/1507402.pdf",
    "APOBEC3G": "https://www.ncbi.nlm.nih.gov/gene/60489",
    "HIV-1 Vif": "https://pubchem.ncbi.nlm.nih.gov/protein/P69723",
}


def digest(value):
    # JSON turns integer page keys into strings. Canonicalize before sorting
    # so a 12-page layout has the same checksum before and after saving.
    canonical = json.loads(json.dumps(value, ensure_ascii=False, default=str))
    return hashlib.sha256(
        json.dumps(canonical, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def atomic_json(path, value):
    import os, uuid

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _compatibility_spans(text, source):
    """Match compatibility spellings, retaining exact original span offsets.

    Only the matching view is normalized; untouched formulae, superscripts
    and the source evidence are never rewritten. A match may not cut through
    a ligature's expansion into multiple characters.
    """
    pattern = re.compile(
        r"(?<!\w)" + re.escape(unicodedata.normalize("NFKC", source)) + r"(?!\w)", re.I
    )
    if text.isascii():
        return [(m.start(), m.end()) for m in pattern.finditer(text)]
    pieces = []
    boundaries = {0: 0}
    length = 0
    for index, char in enumerate(text):
        piece = unicodedata.normalize("NFKC", char)
        pieces.append(piece)
        length += len(piece)
        boundaries[length] = index + 1
    return [
        (boundaries[m.start()], boundaries[m.end()])
        for m in pattern.finditer("".join(pieces))
        if m.start() in boundaries and m.end() in boundaries
    ]


def protect_terms(text, lang_out, *, source_mapping=None, term_library=None):
    if not _is_simplified_chinese(lang_out):
        return text, {}
    mapping = {}
    used = set(TOKEN.findall(text))
    # Longest expressions first; no unverified model-generated glossary is
    # treated as authoritative replacement text.
    terms = dict(TRUSTED_TERMS)
    case_flags = {}
    if term_library is not None:
        from pdf2zh.term_library import normalized

        keys = {normalized(s): s for s in terms}
        for surface, term in term_library.surfaces():
            old = keys.get(normalized(surface))
            if old is not None:
                terms.pop(old, None)
            terms[surface] = term.target
            case_flags[surface] = term.case_sensitive
            keys[normalized(surface)] = surface
    if re.match(r"^[*∗]?\s*Equal contribution\.", text, re.I):
        # Literal source names and institutions stay unchanged inside prose.
        for name in re.findall(
            r"\b[A-Z][a-z]+(?:\s+[A-Z]\.)?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b", text
        ):
            terms[name] = name
        for name in re.findall(r"\b[A-Z][a-z]{2,}\b", text):
            if name not in {
                "Equal",
                "Listing",
                "Work",
                "The",
                "This",
                "That",
                "They",
                "With",
                "Also",
                "While",
                "We",
                "Our",
                "His",
                "Her",
            }:
                terms[name] = name
    for source in sorted(
        terms, key=lambda s: len(unicodedata.normalize("NFKC", s)), reverse=True
    ):
        if term_library is not None and source in case_flags:
            from pdf2zh.term_library import term_spans

            spans = term_spans(text, source, case_flags[source])
        else:
            spans = _compatibility_spans(text, source)
        if not spans:
            continue
        pieces = []
        cursor = 0
        for start, end in spans:
            index = 1
            while f"{{v{index}}}" in used:
                index += 1
            token = f"{{v{index}}}"
            used.add(token)
            mapping[token] = terms[source]
            if source_mapping is not None:
                source_mapping[token] = text[start:end]
            pieces.extend([text[cursor:start], token])
            cursor = end
        pieces.append(text[cursor:])
        text = "".join(pieces)
    return text, mapping


def split_complete_sentences(text):
    """Keep citations with their preceding sentence when retrying a failed request."""
    parts = []
    start = 0
    for boundary in _SENTENCE_BREAK.finditer(text):
        if _is_safe_sentence_boundary(text, boundary.start()):
            parts.append(text[start : boundary.end()].strip())
            start = boundary.end()
    parts.append(text[start:].strip())
    return [part for part in parts if part]


def sentence_chunks(text, limit=300, hard_limit=900):
    chunks = []
    while len(text) > limit:
        # Cut at a completed sentence where possible. A scientific sentence may
        # legitimately exceed the soft limit; look ahead before falling back to
        # a mid-sentence whitespace split so polarity and causal clauses stay
        # together. Never exceed the translator's bounded request size.
        # PDF citations can follow punctuation with no space before either
        # the superscript or the next sentence. Keep them with their sentence.
        boundaries = []
        for match in _SENTENCE_BREAK.finditer(text):
            if match.end() > max(limit, hard_limit):
                break
            if _is_safe_sentence_boundary(text, match.start()):
                boundaries.append(match.end())
        candidates = [cut for cut in boundaries if limit // 3 <= cut <= limit]
        if candidates:
            cut = candidates[-1]
        else:
            forward = [cut for cut in boundaries if cut > limit]
            if forward:
                cut = forward[0]
            else:
                spaces = []
                for boundary in re.finditer(r"\s+", text[:limit]):
                    if boundary.end() < limit // 3:
                        continue
                    punctuation_index = boundary.start() - 1
                    if (
                        punctuation_index >= 0
                        and text[punctuation_index] == "."
                        and not _is_safe_sentence_boundary(text, punctuation_index)
                    ):
                        continue
                    spaces.append(boundary.end())
                cut = spaces[-1] if spaces else -1
        if cut <= 0:
            # Keep an indivisible identifier or formula intact, even if that
            # means this source fragment exceeds the soft character limit.
            cut = text.find(" ", limit)
            if cut < 0:
                break
        for token in TOKEN.finditer(text):
            if token.start() < cut < token.end():
                cut = token.start() if token.start() else token.end()
                break
        if cut <= 0:
            break
        chunks.append(text[:cut].strip())
        text = text[cut:].lstrip()
    if text.strip():
        chunks.append(text.strip())
    return chunks


def normalize_tokens(text):
    # Accept harmless full-width brackets/spacing, not missing/changed indices.
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\{\s*[vV]\s*(\d+)\s*\}", r"{v\1}", text)


def _is_simplified_chinese(lang_out):
    return str(lang_out).casefold().replace("_", "-") in {
        "zh",
        "zh-cn",
        "zh-hans",
        "简体中文",
        "simplified chinese",
    }


def check_translation(source, target, lang_out="zh"):
    errors, warnings = [], []
    if not target.strip():
        errors.append("empty_translation")
    if Counter(TOKEN.findall(source)) != Counter(TOKEN.findall(target)):
        errors.append("protected_token_mismatch")
    plain_source, plain_target = normalize_tokens(
        TOKEN.sub("", source)
    ), normalize_tokens(TOKEN.sub("", target))
    errors.extend(formula_surface_errors(source, target))
    plain_source, plain_target = numeric_text(plain_source), numeric_text(plain_target)
    numbers = numeric_values
    source_numbers = numbers(plain_source)
    target_numbers = numbers(plain_target)
    spelled = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
        "twenty",
    ]
    allowed_written = Counter(
        {
            str(i): len(re.findall(r"\b" + word + r"\b", plain_source, re.I))
            for i, word in enumerate(spelled)
        }
    )
    # A small local model may naturally render a source count such as "2 parts"
    # as "两批" or "1 year" as "一年". Accept that spelling only when it
    # accounts for a number attested in the source (or an explicitly spelled
    # English number), and only before an unambiguous unit/counter. This avoids
    # treating ordinary Chinese articles such as "一项研究" as invented data.
    for value, count in chinese_quantity_values(plain_target).items():
        available = source_numbers[value] + allowed_written[value]
        accepted = min(count, max(0, available - target_numbers[value]))
        target_numbers[value] += accepted
    missing = source_numbers - target_numbers
    if missing:
        errors.append("missing_numbers:" + ",".join(missing))
    # Written Chinese quantities were admitted above only to satisfy a matching
    # source count; Arabic additions remain strict.
    added = target_numbers - source_numbers - allowed_written
    if added:
        errors.append("added_numbers:" + ",".join(added))
    units = {
        r"mg/kg": r"mg/kg|毫克(?:[／/](?:千克|公斤)|每(?:千克|公斤))",
        r"mg/mL": r"mg/mL|毫克(?:[／/]毫升|每毫升)",
        r"μM": r"μM|微摩尔",
        r"mM": r"mM|毫摩尔",
        r"%": r"%|百分之",
        r"°C": r"°C|摄氏度",
    }
    for unit, translated in units.items():
        required = len(
            re.findall(r"(?<![A-Za-z])" + unit + r"(?![A-Za-z])", plain_source)
        )
        found = len(
            re.findall(
                r"(?<![A-Za-z])(?:" + translated + r")(?![A-Za-z])", plain_target
            )
        )
        if found < required:
            errors.append("missing_units:" + unit)
    lost_pairs = numeric_unit_pairs(plain_source) - numeric_unit_pairs(plain_target)
    if lost_pairs:
        errors.append("changed_number_unit_pairs:" + repr(dict(lost_pairs)))
    if len(plain_source) > 120 and len(plain_target) < len(plain_source) * 0.12:
        errors.append("suspiciously_short_translation")
    chinese_target = _is_simplified_chinese(lang_out)
    source_has_negation = bool(_SOURCE_NEGATION.search(plain_source))
    source_has_uncertainty = bool(
        re.search(
            r"\b(?:may|might|could|uncertain|preliminary)\b",
            plain_source,
            re.I,
        )
    )
    has_incubation_conditions = any(
        pattern.search(plain_source) for pattern in _INCUBATION_CONDITION_PATTERNS
    )
    if chinese_target:
        if _negated_sentence_count(
            plain_source, _SOURCE_NEGATION
        ) > _negated_sentence_count(
            plain_target, _TARGET_NEGATION
        ) or _missing_sentence_signal(
            plain_source, plain_target, _SOURCE_NEGATION, _TARGET_NEGATION
        ):
            warnings.append("negation_requires_review")
        if _negated_sentence_count(
            plain_source, _SOURCE_ADDITIVE
        ) > _negated_sentence_count(
            plain_target, _TARGET_ADDITIVE
        ) or _missing_sentence_signal(
            plain_source, plain_target, _SOURCE_ADDITIVE, _TARGET_ADDITIVE
        ):
            warnings.append("additive_relation_requires_review")
        if _prevention_sentence_count(plain_source) > _negated_sentence_count(
            plain_target, _TARGET_PREVENTION
        ):
            warnings.append("prevention_requires_review")
        if _negated_sentence_count(
            plain_source, _SOURCE_EXCLUSIVE_CONDITION
        ) > _negated_sentence_count(
            plain_target, _TARGET_EXCLUSIVE_CONDITION
        ) or _missing_sentence_signal(
            plain_source,
            plain_target,
            _SOURCE_EXCLUSIVE_CONDITION,
            _TARGET_EXCLUSIVE_CONDITION,
        ):
            warnings.append("exclusive_condition_requires_review")
        # A paragraph can retain both numbers and units while reversing their
        # relationship (for example, "incubate for 6 h at 37 °C"). Check that the
        # translated Chinese keeps temperature -> incubation -> duration order.
        for pattern in _INCUBATION_CONDITION_PATTERNS:
            for condition in pattern.finditer(plain_source):
                temperature = numeric_text(condition.group("temperature"))
                temperature = re.escape(temperature).replace(r"\-", r"[-−]")
                duration = re.escape(numeric_text(condition.group("duration")))
                unit = condition.group("duration_unit").casefold()
                if unit.startswith(("d", "day")):
                    translated_units = r"(?:d|day|days|天)"
                elif unit.startswith(("m", "min")):
                    translated_units = r"(?:min|mins|minute|minutes|分钟)"
                else:
                    translated_units = r"(?:h|hr|hrs|hour|hours|小时)"
                translated_condition = re.compile(
                    temperature
                    + r"\s*°\s*C.{0,60}(?:孵育|培养|温育|培育).{0,60}"
                    + duration
                    + r"\s*"
                    + translated_units,
                    re.I,
                )
                if not translated_condition.search(plain_target):
                    warnings.append("incubation_conditions_requires_review")
                    break
            if "incubation_conditions_requires_review" in warnings:
                break
        # "可以" can express ability (could), but it cannot by itself preserve
        # tentative evidence (may/might). "能够" is likewise an ability cue only,
        # accepted by the could fallback, never by _TARGET_TENTATIVE.
        # Count tentative sentences as well so
        # a retained "可能" elsewhere cannot mask an overclaimed sentence.
        if (
            (
                _negated_sentence_count(plain_source, _SOURCE_TENTATIVE)
                > _negated_sentence_count(plain_target, _TARGET_TENTATIVE)
            )
            or _missing_sentence_signal(
                plain_source, plain_target, _SOURCE_TENTATIVE, _TARGET_TENTATIVE
            )
            or (
                source_has_uncertainty
                and not re.search(
                    r"可能|或许|尚|初步|不确定|可|也许|能够", plain_target
                )
            )
        ):
            warnings.append("uncertainty_requires_review")
    elif (
        source_has_negation
        or source_has_uncertainty
        or has_incubation_conditions
        or _SOURCE_ADDITIVE.search(plain_source)
        or _SOURCE_PREVENTION.search(plain_source)
        or _SOURCE_EXCLUSIVE_CONDITION.search(plain_source)
    ):
        # These semantic patterns currently encode Simplified Chinese wording.
        # Do not create false positives for other targets; keep the blind spot
        # explicit so downstream review cannot mistake it for a clean pass.
        warnings.append("language_specific_semantic_checks_unavailable")
    return errors, warnings


class ModelCoolingRequired(RuntimeError):
    pass


class TranslationQualityError(ValueError):
    def __init__(self, source, target, errors):
        self.source, self.target = source, target
        super().__init__("译文结构校验失败：" + "; ".join(errors))


def prepare_translation_source(text, lang_out="zh", *, term_library=None):
    """Return protected source, target mappings and source-attested spans."""
    original_markers = set(TOKEN.findall(text))
    source_mapping = {}
    prepared, terms = protect_terms(
        text, lang_out, source_mapping=source_mapping, term_library=term_library
    )
    curated_count = len(terms)
    used = set(TOKEN.findall(prepared))

    def citation(match):
        n = 1
        while f"{{v{n}}}" in used:
            n += 1
        token = f"{{v{n}}}"
        used.add(token)
        terms[token] = match.group()
        source_mapping[token] = match.group()
        return token

    prepared = re.sub(r"\[\s*\d+(?:[\s,;–—-]+\d+)*\s*\]", citation, prepared)
    # Preserve the paper's named C-dot treatment arms, including their
    # temperature suffixes, as indivisible labels. A partial match can leave
    # the suffix looking like a signed measurement to the numeric checker.
    prepared = re.sub(
        r"(?<!\w)C-dots?(?:-[A-Z][A-Za-z0-9]*){1,5}(?:-\d+(?:\.\d+)?\s*°\s*C)?(?!\w)",
        citation,
        prepared,
    )
    # Superscripts/subscripts extracted from PDFs may sit beside a unit or a
    # chemical formula as a global marker. Keep that short source identity
    # together so the model never sees a dangling `cm−` and invents `1`, or
    # rewrites `NaBH {v...}` as a different formula.
    # Chemical identities need either multiple element symbols or a subscript
    # digit. A single capitalized word such as "In", "If", "No" or "As" is
    # prose, not a formula prefix, even when a PDF formula marker follows it.
    chemical_formula_prefix = r"(?:(?:[A-Z][a-z]?\d*){2,}|[A-Z][a-z]?\d+)"
    formula_prefix = (
        r"(?:"
        + chemical_formula_prefix
        + r"|(?:cm|mm|nm|μm|µm|pm|mL|mg|μg|kg|mol|μM|mM|eV|mV|U/mg|kDa|Da|M)[−–-]?)"
    )

    def scientific_identity(match):
        # Only source formula markers, never newly introduced terminology
        # markers. Ordinary words such as "For {term}" remain translatable.
        return (
            citation(match)
            if any(t in original_markers for t in TOKEN.findall(match.group()))
            else match.group()
        )

    # Keep a source-attested value and superscripted unit together, too.
    # This is exact protection, not a relaxed number/unit comparison.
    measured_unit = (
        r"(?:cm|mm|nm|μm|µm|pm|mL|mg|μg|kg|mol|μM|mM|eV|mV|U/mg|kDa|Da|M)[−–-]?"
    )
    prepared = re.sub(
        r"(?<![A-Za-z0-9])(?:\d+(?:\.\d+)?\s*)" + measured_unit + r"\s*\{v\d+\}",
        scientific_identity,
        prepared,
    )
    prepared = re.sub(
        r"(?<![A-Za-z0-9])" + formula_prefix + r"\s*\{v\d+\}",
        scientific_identity,
        prepared,
    )
    prepared = re.sub(r"\{v\d+\}\s*H[- ]NMR", scientific_identity, prepared)
    prepared = re.sub(
        r"\{v\d+\}\s*[-–−]\s*\d+(?:\.\d+)?\s*°\s*C", scientific_identity, prepared
    )
    # Quantities stay indivisible at both model requests and chunk boundaries.
    # Preserve the source spelling; validate it again after full restoration.
    from pdf2zh.retain_invariants import ALIASES, NUMBER

    unit_names = {
        n
        for names in ALIASES.values()
        for n in names
        if n.isascii() or n.startswith(("μ", "µ", "°"))
    }
    unit_names.update({"M", "ppm"})
    unit_pattern = "|".join(
        re.escape(n) for n in sorted(unit_names, key=len, reverse=True)
    )
    comparison = r"(?:(?:[<>]=?|[≤≥])\s*)?"
    quantity = (
        comparison
        + "(?:"
        + NUMBER.pattern
        + r")\s*(?:"
        + unit_pattern
        + r")(?![A-Za-z/])"
    )
    prepared = re.sub(quantity, citation, prepared)

    def identifier(match):
        value = match.group()
        if TOKEN.fullmatch(value) or not any(c.isdigit() for c in value):
            return value
        return citation(match)

    prepared = CHEMICAL_CHARGE.sub(citation, prepared)
    prepared = re.sub(
        r"\{v\d+\}|(?<!\w)[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*(?!\w)",
        identifier,
        prepared,
    )
    return prepared, terms, source_mapping, curated_count


def restore_protection(text, mapping):
    """Expand nested identities while leaving source formula markers intact."""
    for _ in range(len(mapping) + 1):
        restored = TOKEN.sub(lambda m: mapping.get(m.group(), m.group()), text)
        if restored == text:
            if any(t in mapping for t in TOKEN.findall(text)):
                raise ValueError("保护映射存在循环")
            # A protected Chinese glossary term can sit between two chunks
            # whose English whitespace was retained independently. Remove
            # only spaces directly adjacent to the restored Han term; keep
            # boundaries between Chinese text and formulas/units intact.
            for value in set(mapping.values()):
                if not isinstance(value, str) or not re.search(
                    r"[\u3400-\u9fff]", value
                ):
                    continue
                term = re.escape(value)
                text = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=" + term + r")", "", text)
                text = re.sub(r"(?<=" + term + r")\s+(?=[\u3400-\u9fff])", "", text)
            return text
        text = restored
    raise ValueError("保护映射无法完整恢复")


def translate_direct(
    text,
    translator,
    *,
    lang_out="zh",
    cancel=None,
    term_library=None,
    chunk_cache=None,
    read_cache=True,
):
    """Translate protected chunks without the paragraph quality review.

    Original PDF codes must survive even in direct delivery. Retry failed
    chunks with alternate codes, then with smaller fragments if needed.
    """
    from pdf2zh.retain_backend import _cancel

    prepared, terms, _, curated_count = prepare_translation_source(
        text,
        lang_out,
        term_library=term_library,
    )
    chunks = sentence_chunks(prepared)
    outputs = []
    requests = 0
    code_retries = 0
    source_fragments = 0

    def request(payload):
        nonlocal requests
        _cancel(cancel)
        if (
            getattr(translator, "resource_warning_event", None) is not None
            and translator.resource_warning_event.is_set()
        ):
            raise ModelCoolingRequired(
                "bounded batch completed; release model before continuing"
            )
        translate = getattr(translator, "do_translate", None) or translator.translate
        requests += 1
        return translate(payload)

    def restored_codes(fragment):
        return inline_code_counts(restore_protection(fragment, terms))

    def recover(chunk, required_codes):
        retry = retry_inline_codes(chunk, request)
        if retry is not None and restored_codes(retry) == required_codes:
            return retry
        fragments = sentence_chunks(chunk, limit=200, hard_limit=280)
        if len(fragments) <= 1:
            return None

        translated_fragments = []
        for fragment in fragments:
            expected = restored_codes(fragment)
            response = request(fragment)
            candidate = (
                normalize_tokens(response.strip()) if isinstance(response, str) else ""
            )
            if restored_codes(candidate) != expected:
                candidate = retry_inline_codes(fragment, request)
            if not candidate:
                return None
            source_fragment = restore_protection(fragment, terms)
            target_fragment = restore_protection(candidate, terms)
            errors, _ = check_translation(source_fragment, target_fragment, lang_out)
            if errors:
                return None
            translated_fragments.append(candidate)
        return " ".join(translated_fragments)

    for chunk in chunks:
        _cancel(cancel)
        required_codes = restored_codes(chunk)
        chunk_key = digest([chunk, terms, lang_out, "retain-direct-chunk-v1"])
        chunk_path = Path(chunk_cache) / f"{chunk_key}.json" if chunk_cache else None
        target = None
        if read_cache and chunk_path and chunk_path.is_file():
            try:
                record = json.loads(chunk_path.read_text())
                candidate = record["target"]
                if (
                    record.get("key") == chunk_key
                    and isinstance(candidate, str)
                    and candidate.strip()
                    and record.get("integrity") == digest([chunk_key, candidate])
                    and restored_codes(candidate) == required_codes
                ):
                    target = candidate
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if target is None:
            raw_target = request(chunk)
            if not isinstance(raw_target, str) or not raw_target.strip():
                raise ValueError("模型返回空译文")
            target = normalize_tokens(raw_target.strip())
            if restored_codes(target) != required_codes:
                before_retry = requests
                retry = recover(chunk, required_codes)
                code_retries += requests - before_retry
                if retry is None or restored_codes(retry) != required_codes:
                    outputs.append(chunk)
                    source_fragments += 1
                    continue
                target = retry
            if chunk_path:
                atomic_json(
                    chunk_path,
                    {
                        "key": chunk_key,
                        "source": chunk,
                        "target": target,
                        "integrity": digest([chunk_key, target]),
                    },
                )
        outputs.append(target)

    translated = restore_protection(" ".join(outputs), terms)
    if not translated.strip():
        raise ValueError("模型返回空译文")
    if inline_code_counts(translated) != inline_code_counts(text):
        raise TranslationQualityError(text, translated, ["protected_token_mismatch"])
    return translated, {
        "protected_terms": curated_count,
        "protected_literals": len(terms) - curated_count,
        "requests": requests,
        "inline_code_retries": code_retries,
        "source_fragments_preserved": source_fragments,
    }


def _check_chunk(chunk, result, lang_out):
    errors, warn = check_translation(chunk, result, lang_out)
    if (
        str(lang_out).casefold()
        in {"zh", "zh-cn", "zh-hans", "简体中文", "simplified chinese"}
        and re.search(r"\bwe call our particular\b", chunk, re.I)
        and not re.search(r"称|命名|叫作|叫做", result)
    ):
        errors.append("naming_relation_requires_retry")
    identifier = chunk.strip().strip(".,;:()[]{}<>")
    is_link = bool(_STANDALONE_LINK.fullmatch(identifier))
    if (
        str(lang_out).casefold()
        in {"zh", "zh-cn", "zh-hans", "简体中文", "simplified chinese"}
        and not is_link
        and len(re.findall(r"[A-Za-z]{3,}", chunk)) >= 4
        and not re.search(r"[\u4e00-\u9fff]", result)
    ):
        errors.append("no_target_language_text")
    return errors, warn


def _validate_checked_chunk(chunk, proof, lang_out):
    try:
        if not isinstance(proof, dict) or not isinstance(
            proof.get("warnings", []), list
        ):
            return False
        if not all(isinstance(w, str) for w in proof.get("warnings", [])):
            return False
        target = proof["target"]
        if proof.get("source") != chunk or proof.get("errors"):
            return False
        if (
            proof.get("integrity") != digest([chunk, target])
            or _check_chunk(chunk, target, lang_out)[0]
        ):
            return False
        anchor = proof.get("anchor_fallback")
        if anchor is None:
            return True
        anchors = anchor["anchors"]
        segments = anchor["segments"]
        if anchors != TOKEN.findall(chunk) or len(segments) != len(anchors) + 1:
            return False
        rebuilt_source = []
        rebuilt_target = []
        for index, segment in enumerate(segments):
            segment_source = segment["source"]
            segment_target = segment["target"]
            if (
                segment.get("integrity") != digest([segment_source, segment_target])
                or _check_chunk(segment_source, segment_target, lang_out)[0]
            ):
                return False
            rebuilt_source.append(segment_source)
            rebuilt_target.append(segment_target)
            if index < len(anchors):
                rebuilt_source.append(anchors[index])
                rebuilt_target.append(anchors[index])
        if "".join(rebuilt_source) != chunk or "".join(rebuilt_target) != target:
            return False
        return anchor.get("integrity") == digest([anchors, segments])
    except (KeyError, TypeError, ValueError):
        return False


_SEMANTIC_WARNINGS = {
    "negation_requires_review",
    "incubation_conditions_requires_review",
    "uncertainty_requires_review",
    "language_specific_semantic_checks_unavailable",
    "additive_relation_requires_review",
    "prevention_requires_review",
    "exclusive_condition_requires_review",
}


def _refresh_checked_warnings(proof, lang_out):
    from copy import deepcopy

    proof = deepcopy(proof)
    warnings = set(proof.get("warnings", [])) - _SEMANTIC_WARNINGS
    warnings.update(_check_chunk(proof["source"], proof["target"], lang_out)[1])
    for segment in (proof.get("anchor_fallback") or {}).get("segments", []):
        warnings.update(_check_chunk(segment["source"], segment["target"], lang_out)[1])
    proof["warnings"] = sorted(warnings)
    return proof


def refresh_translation_warnings(source, target, quality, *, lang_out="zh"):
    """Refresh review signals after a caller validates a cached structural proof.

    This preserves expensive valid translations, but never treats an old empty
    warning list as evidence that the current semantic rules passed.
    """
    from copy import deepcopy

    quality = deepcopy(quality)
    warnings = set(quality.get("warnings", [])) - _SEMANTIC_WARNINGS
    warnings.update(check_translation(source, target, lang_out)[1])
    quality["checked_chunks"] = [
        _refresh_checked_warnings(p, lang_out) for p in quality["checked_chunks"]
    ]
    for proof in quality["checked_chunks"]:
        warnings.update(proof["warnings"])
    quality["warnings"] = sorted(warnings)
    return quality


def validate_cached_translation(
    source, target, quality, *, lang_out="zh", term_library=None
):
    """Revalidate a whole-paragraph cache against its checked source chunks.

    Legacy proof records may be reused only after current source protection,
    chunk coverage, proof digests and all current structural checks succeed.
    """
    if (
        not isinstance(quality, dict)
        or not isinstance(target, str)
        or not target.strip()
    ):
        return False
    if not isinstance(quality.get("warnings", []), list) or not all(
        isinstance(w, str) for w in quality.get("warnings", [])
    ):
        return False
    if quality.get("failure") or quality.get("errors"):
        return False
    proofs = quality.get("checked_chunks")
    if not isinstance(proofs, list) or not proofs:
        return False
    try:
        if quality.get("proof_revision") not in (None, QUALITY_PROOF_REVISION):
            return False
        if quality.get("term_library_fingerprint") != (
            term_library.fingerprint if term_library is not None else None
        ):
            return False
        prepared, terms, source_mapping, _ = prepare_translation_source(
            source, lang_out, term_library=term_library
        )
        if quality.get("prepared_source_digest") not in (None, digest(prepared)):
            return False
        if (
            quality.get("protection_map") != terms
            or quality.get("source_protection_map") != source_mapping
        ):
            return False
        proof_sources = []
        proof_targets = []
        for proof in proofs:
            chunk = proof["source"]
            translated = proof["target"]
            if not isinstance(chunk, str) or not isinstance(translated, str):
                return False
            if not _validate_checked_chunk(chunk, proof, lang_out):
                return False
            proof_sources.append(chunk)
            proof_targets.append(translated)
        # Chunk boundaries may change between revisions, but the ordered
        # checked source must still cover this exact protected paragraph.
        if (
            re.sub(r"\s+", " ", " ".join(proof_sources)).strip()
            != re.sub(r"\s+", " ", prepared).strip()
        ):
            return False
        reconstructed = restore_protection(" ".join(proof_targets), terms)
        if reconstructed != target:
            return False
        if check_translation(source, target, lang_out)[0]:
            return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def translate_checked(
    text, translator, *, lang_out="zh", cancel=None, term_library=None
):
    prepared, terms, source_mapping, curated_count = prepare_translation_source(
        text, lang_out, term_library=term_library
    )
    chunks = sentence_chunks(prepared)
    outputs, warnings, attempts, proofs, uncached, chunk_hits = [], [], 0, [], 0, 0

    def cached_chunk(chunk):
        nonlocal chunk_hits
        if not getattr(translator, "chunk_checkpoint", None):
            return None
        chunk_path = Path(translator.chunk_checkpoint) / (
            digest([chunk, terms, source_mapping, lang_out]) + ".json"
        )
        if not getattr(translator, "read_chunk_cache", True) or not chunk_path.exists():
            return None
        try:
            record = json.loads(chunk_path.read_text())
            if _validate_checked_chunk(chunk, record, lang_out):
                record = _refresh_checked_warnings(record, lang_out)
                proofs.append(record)
                warnings.extend(record.get("warnings", []))
                chunk_hits += 1
                return record["target"]
        except (KeyError, ValueError, OSError):
            pass
        return None

    def translate_anchor_segments(chunk):
        """Translate text intervals independently, then restore exact anchors."""
        nonlocal attempts
        matches = list(TOKEN.finditer(chunk))
        if not matches:
            raise TranslationQualityError(chunk, "", ["protected_token_mismatch"])
        anchors = [match.group() for match in matches]
        source_segments = []
        cursor = 0
        for match in matches:
            source_segments.append(chunk[cursor : match.start()])
            cursor = match.end()
        source_segments.append(chunk[cursor:])
        target_segments = []
        segment_proofs = []
        segment_warnings = []
        for source_segment in source_segments:
            leading = source_segment[
                : len(source_segment) - len(source_segment.lstrip())
            ]
            trailing = source_segment[len(source_segment.rstrip()) :]
            core = source_segment.strip()
            if not core:
                target_segment = source_segment
            else:
                from pdf2zh.retain_backend import _cancel

                _cancel(cancel)
                if (
                    getattr(translator, "resource_warning_event", None) is not None
                    and translator.resource_warning_event.is_set()
                ):
                    raise ModelCoolingRequired(
                        "bounded batch completed; release model before continuing"
                    )
                attempts += 1
                raw_translate = (
                    getattr(translator, "do_translate", None) or translator.translate
                )
                target_core = normalize_tokens(raw_translate(core).strip())
                segment_errors, segment_warn = _check_chunk(core, target_core, lang_out)
                if segment_errors:
                    raise TranslationQualityError(core, target_core, segment_errors)
                target_segment = leading + target_core + trailing
                segment_warnings.extend(segment_warn)
            target_segments.append(target_segment)
            segment_proofs.append(
                {
                    "source": source_segment,
                    "target": target_segment,
                    "integrity": digest([source_segment, target_segment]),
                }
            )
        target_parts = []
        for index, target_segment in enumerate(target_segments):
            target_parts.append(target_segment)
            if index < len(anchors):
                target_parts.append(anchors[index])
        target = "".join(target_parts)
        proof = {
            "anchors": anchors,
            "segments": segment_proofs,
            "integrity": digest([anchors, segment_proofs]),
        }
        return target, proof, segment_warnings

    def translate_chunk(chunk, *, depth=0, root=True):
        nonlocal attempts, uncached
        from pdf2zh.retain_backend import _cancel

        _cancel(cancel)
        cached = cached_chunk(chunk)
        if cached is not None:
            return cached
        if (
            getattr(translator, "resource_warning_event", None) is not None
            and translator.resource_warning_event.is_set()
        ):
            raise ModelCoolingRequired(
                "bounded batch completed; release model before continuing"
            )
        if root:
            uncached += 1
        errors, result, warn = [], "", []
        retry_limit = max(80, min(240, len(chunk) // 2))
        retry_parts = (
            sentence_chunks(chunk, retry_limit, hard_limit=retry_limit)
            if depth < 4 and len(chunk) > retry_limit
            else []
        )
        # Retry a failed long request as smaller source fragments. Never put
        # retry instructions containing placeholder syntax into the source
        # prompt: HY-MT2 may translate that instruction verbatim.
        for attempt in range(2):
            attempts += 1
            raw_translate = (
                getattr(translator, "do_translate", None) or translator.translate
            )
            # BaseTranslator.translate writes SQLite even with ignore_cache=True.
            # Only the caller may persist a result after this checker accepts it.
            result = normalize_tokens(raw_translate(chunk).strip())
            errors, warn = _check_chunk(chunk, result, lang_out)
            if not errors:
                warnings.extend(warn)
                proof = {
                    "source": chunk,
                    "target": result,
                    "errors": errors,
                    "warnings": warn,
                    "integrity": digest([chunk, result]),
                }
                proofs.append(proof)
                if getattr(translator, "chunk_checkpoint", None):
                    chunk_path = Path(translator.chunk_checkpoint) / (
                        digest([chunk, terms, source_mapping, lang_out]) + ".json"
                    )
                    atomic_json(chunk_path, proof)
                return result
            # A smaller source window gives HY-MT2 a chance to retain all
            # sentences and markers without changing the protected data.
            if attempt == 0:
                if len(retry_parts) <= 1:
                    continue
                break
        if len(retry_parts) > 1:
            return " ".join(
                translate_chunk(part, depth=depth + 1, root=False)
                for part in retry_parts
            )
        if errors and all(error == "protected_token_mismatch" for error in errors):
            _cancel(cancel)
            if (
                getattr(translator, "resource_warning_event", None) is not None
                and translator.resource_warning_event.is_set()
            ):
                raise ModelCoolingRequired(
                    "bounded batch completed; release model before continuing"
                )
            anchored_target, anchor_proof, anchor_warnings = translate_anchor_segments(
                chunk
            )
            anchor_errors, anchor_chunk_warnings = _check_chunk(
                chunk, anchored_target, lang_out
            )
            if not anchor_errors:
                anchor_warnings.extend(anchor_chunk_warnings)
                anchor_warnings.append("protected_anchor_fallback_requires_review")
                proof = {
                    "source": chunk,
                    "target": anchored_target,
                    "errors": [],
                    "warnings": anchor_warnings,
                    "integrity": digest([chunk, anchored_target]),
                    "anchor_fallback": anchor_proof,
                }
                proofs.append(proof)
                warnings.extend(anchor_warnings)
                if getattr(translator, "chunk_checkpoint", None):
                    chunk_path = Path(translator.chunk_checkpoint) / (
                        digest([chunk, terms, source_mapping, lang_out]) + ".json"
                    )
                    atomic_json(chunk_path, proof)
                return anchored_target
            errors = anchor_errors
            result = anchored_target
        if errors:
            raise TranslationQualityError(chunk, result, errors)

    for chunk in chunks:
        outputs.append(translate_chunk(chunk))
    translated = restore_protection(" ".join(outputs), terms)
    final_errors, final_warnings = check_translation(text, translated, lang_out)
    if final_errors:
        raise TranslationQualityError(text, translated, final_errors)
    warnings.extend(final_warnings)
    return translated, {
        "proof_revision": QUALITY_PROOF_REVISION,
        "term_library_fingerprint": (
            term_library.fingerprint if term_library is not None else None
        ),
        "prepared_source_digest": digest(prepared),
        "chunks": len(proofs),
        "requests": attempts,
        "retries": attempts - uncached,
        "chunk_cache_hits": chunk_hits,
        "warnings": sorted(set(warnings)),
        "protection_map": terms,
        "source_protection_map": source_mapping,
        "checked_chunks": proofs,
        "protected_terms": curated_count,
        "protected_literals": len(terms) - curated_count,
    }
