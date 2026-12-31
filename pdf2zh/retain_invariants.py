"""Dependency-free numeric and unit invariants used by inference and rendering."""

from collections import Counter
from datetime import date
from decimal import Decimal, InvalidOperation
import re, unicodedata

CHEMICAL_CHARGE = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Z][a-z]?){1,4}\d+[+−-](?![A-Za-z0-9])"
)


def formula_surface_errors(source, target):
    def plain(text):
        return re.sub(r"\{v\d+\}", "", unicodedata.normalize("NFKC", text))

    source, target = plain(source), plain(target)
    errors = []
    if Counter(c for c in target if c in "{}") - Counter(
        c for c in source if c in "{}"
    ):
        errors.append("added_formula_delimiters")
    charges = lambda text: Counter(
        m.replace("−", "-") for m in CHEMICAL_CHARGE.findall(text)
    )
    if charges(source) - charges(target):
        errors.append("chemical_charge_mismatch")
    return errors


NUMBER = re.compile(
    r"(?<![A-Za-z0-9%])(?<!\d\.)[-+]?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?"
)
ALIASES = {
    "mg/kg": ["mg/kg", "毫克/千克", "毫克/公斤", "毫克每千克", "毫克每公斤"],
    "mg/mL": ["mg/mL", "毫克/毫升", "毫克每毫升"],
    "μM": ["μM", "微摩尔"],
    "mM": ["mM", "毫摩尔"],
    "%": ["%", "百分之"],
    "°C": ["°C", "℃", "摄氏度"],
    "h": ["h", "hours", "hour", "小时"],
    "min": ["min", "minutes", "minute", "分钟"],
    "nm": ["nm", "纳米"],
    "μm": ["μm", "微米"],
    "mL": ["mL", "毫升"],
}
ALIASES.update(
    {
        "mg": ["mg", "毫克"],
        "μg": ["μg", "微克"],
        "ng": ["ng", "纳克"],
        "g": ["g", "克"],
        "kg": ["kg", "千克"],
        "μg/mL": ["μg/mL", "微克/毫升"],
        "ng/mL": ["ng/mL", "纳克/毫升"],
        "nM": ["nM", "纳摩尔"],
        "mol": ["mol", "摩尔"],
        "mmol": ["mmol", "毫摩尔"],
        "μmol": ["μmol", "微摩尔"],
        "mV": ["mV", "毫伏"],
        "mL": ["mL", "ml", "毫升"],
        "μL": ["μL", "μl", "微升"],
        "mm": ["mm", "毫米"],
        "cm": ["cm", "厘米"],
        "K": ["K", "开尔文"],
        "s": ["s", "seconds", "second", "秒"],
    }
)
# K can denote Kelvin and M can denote molarity. Only expand attached
# multipliers directly preceding a count noun used for a corpus or dataset.
_DATASET_COUNT = re.compile(
    r"(?<![\w.])(?P<value>\d+(?:\.\d+)?)(?P<scale>[KM])"
    r"(?=\s+(?:(?:training|test|validation)\s+)?(?:sentences|tokens|examples|documents|records)\b)"
)


def numeric_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = _DATASET_COUNT.sub(
        lambda m: format(
            Decimal(m["value"]) * (1000 if m["scale"] == "K" else 1000000), "f"
        ),
        text,
    )
    # PDF line breaking can split the DOI registrant after its decimal point,
    # e.g. ``10. 1038/s41467-...``. It is still the same protected identifier.
    text = re.sub(r"(?i)\b(10\.)\s+(?=\d{4,9}/)", r"\1", text)
    # Normalize superscript and caret scientific notation, including publisher
    # fonts that expose 10^16 as the adjacent glyph sequence "1016".
    text = re.sub(
        r"([×xX])\s*10(?:\s*\^\s*|\s*)([+−-]?\d{1,3})(?!\d)", r"\1 10e\2", text
    )
    # PyMuPDF can expose a publisher-font minus glyph as STX (U+0002). In the
    # inspected RSC PDFs it appears immediately before signed scientific values.
    text = re.sub(r"\x02(?=\s*\d)", "−", text)

    # Normalize common European decimal commas and PDF line-spaced thousands
    # groups before extracting numeric values (0,01 == 0.01; 20 000 == 20,000).
    def decimal_comma(match):
        prefix = text[: match.start()]
        suffix = text[match.end() :]
        # Preserve compact bracketed citation lists and value separators such as
        # "5% , 37°C" even when PDF extraction removes the visible spacing.
        if prefix.endswith(("[", "(", "{")) or re.search(
            r"(?:百分之|%|°C|摄氏度)\s*$", prefix
        ):
            return match.group()
        # Publisher PDFs commonly expose superscript reference markers as plain
        # text immediately after sentence punctuation (e.g. "... lysate.4,5").
        # These compact pairs are citations, not European decimal-comma values.
        if re.search(r"[.!?。！？]\s*$", prefix):
            return match.group()
        # Numeric citation ranges can also be moved before punctuation by the
        # translator ("...75,76."), or end a source fragment at a block boundary.
        # Treat two multi-digit indices at those boundaries as references.
        if (
            len(match.group(1)) > 1
            and len(match.group(2)) > 1
            and (not suffix.strip() or re.match(r"\s*[.!?。！？;:）)]", suffix))
        ):
            return match.group()
        # Compact numeric labels are lists, not decimal commas (for example,
        # "samples 1,2 were detected" or "figures 3,4."). Keep the rule tied to a
        # label so a decimal such as "value 1,2" still normalizes to 1.2.
        if re.search(
            r"\b(?:samples?|channels?|figures?|figs?|lanes?|groups?|replicates?|"
            r"conditions?|variants?|references?|refs?|wells?|rows?|columns?|"
            r"panels?|peaks?|bands?|patients?|cells?|compounds?|datasets?)\s*$",
            prefix,
            re.I,
        ) or re.search(
            r"(?:样本|样品|通道|图(?:号)?|组|条件|参考文献|文献|孔|行|列|面板|患者|细胞|化合物|数据集)\s*$",
            prefix,
        ):
            return match.group()
        # A compact comma followed by a conjunction and another number is commonly
        # a translated enumeration ("2,3 and 4"), not a decimal value.
        if re.match(r"\s*(?:,|and\b|or\b|&|和|或|及)\s*[+\-]?\d", suffix, re.I):
            return match.group()
        return match.group(1) + "." + match.group(2)

    # Do not start a decimal-comma match after the fractional part of another
    # decimal (e.g. "8.8,10 mM" is pH 8.8 followed by 10 mM).
    text = re.sub(r"(?<![\d.,])(\d+),(\d{1,2})(?!\d)", decimal_comma, text)
    text = re.sub(
        r"(?<!\d)(\d{1,3}(?:[ \u00a0]\d{3})+)(?!\d)",
        lambda m: re.sub(r"[ \u00a0]", "", m.group()),
        text,
    )
    text = text.replace("−", "-")
    # Publisher PDF extraction can leave a visual gap after a true minus sign
    # (for example, ``− 0.0236``). Keep the sign attached before parsing values.
    text = re.sub(r"([+-])\s+(?=\d)", r"\1", text)
    return text


_MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}
_MONTH_PATTERN = r"(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)"
_CHINESE_DATE = re.compile(
    r"(?<!\d)(?P<year>\d{4})\s*年\s*(?P<month>\d{1,2})\s*月\s*(?P<day>\d{1,2})\s*日?(?!\d)"
)
_DAY_MONTH_DATE = re.compile(
    r"(?<![A-Za-z])(?P<day>\d{1,2})(?:st|nd|rd|th)?\s+(?P<month>"
    + _MONTH_PATTERN
    + r")\.?[,]?\s+(?P<year>\d{4})(?!\d)",
    re.IGNORECASE,
)
_MONTH_DAY_DATE = re.compile(
    r"(?<![A-Za-z])(?P<month>"
    + _MONTH_PATTERN
    + r")\.?\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?[,]?\s+(?P<year>\d{4})(?!\d)",
    re.IGNORECASE,
)
_YEAR_MONTH_DATE = re.compile(
    r"(?<!\d)(?P<year>\d{4})\s*年\s*(?P<month>\d{1,2})\s*月(?!\d)"
)
_MONTH_YEAR_DATE = re.compile(
    r"(?<![A-Za-z])(?P<month>" + _MONTH_PATTERN + r")\.?\s+(?P<year>\d{4})(?!\d)",
    re.IGNORECASE,
)
_SCALED_NUMBER = re.compile(
    r"(?P<number>" + NUMBER.pattern + r")\s*"
    r"(?P<scale>trillions?|billions?|millions?|thousands?|hundreds?|万亿|亿|万|千|百)(?![A-Za-z])",
    re.IGNORECASE,
)
_SCALE_VALUES = {
    "hundred": 100,
    "thousand": 1000,
    "million": 1000000,
    "billion": 1000000000,
    "trillion": 1000000000000,
    "百": 100,
    "千": 1000,
    "万": 10000,
    "亿": 100000000,
    "万亿": 1000000000000,
}


def _date_spans(text):
    """Return recognized date spans so numeric dates compare across languages.

    Month names translated to Chinese digits (for example, ``4 January 2023``
    to ``2023年1月4日``) encode the same date but otherwise look like an added
    numeric value to the strict invariant checker. Keep the complete date as one
    canonical value so a changed month or day still fails validation.
    """
    matches = []
    for pattern, order in (
        (_CHINESE_DATE, "ymd"),
        (_DAY_MONTH_DATE, "dmy"),
        (_MONTH_DAY_DATE, "mdy"),
    ):
        for match in pattern.finditer(text):
            parts = match.groupdict()
            month = (
                int(parts["month"])
                if parts["month"].isdigit()
                else _MONTHS[parts["month"].lower().rstrip(".")]
            )
            year = int(parts["year"])
            day = int(parts["day"])
            try:
                canonical = date(year, month, day).isoformat()
            except ValueError:
                continue
            matches.append((match.start(), match.end(), "date:" + canonical))
    for pattern in (_YEAR_MONTH_DATE, _MONTH_YEAR_DATE):
        for match in pattern.finditer(text):
            parts = match.groupdict()
            month = (
                int(parts["month"])
                if parts["month"].isdigit()
                else _MONTHS[parts["month"].lower().rstrip(".")]
            )
            year = int(parts["year"])
            if 1 <= month <= 12:
                matches.append(
                    (match.start(), match.end(), f"month:{year:04d}-{month:02d}")
                )
    matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    selected = []
    end = -1
    for match in matches:
        if match[0] >= end:
            selected.append(match)
            end = match[1]
    return selected


_CHINESE_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CHINESE_SMALL_UNITS = {"十": 10, "百": 100, "千": 1000}
_CHINESE_LARGE_UNITS = {"万": 10000, "亿": 100000000}
_CHINESE_QUANTITY = re.compile(
    r"(?P<number>[零〇一二两三四五六七八九十百千万亿]+)\s*"
    r"(?P<unit>个月|年|月|周|天|日|小时|分钟|秒|篇|批|例|次|名|组|项|轮|只|倍|岁|页|人|维|层)"
)
_CHINESE_ORDINAL = re.compile(r"第(?P<number>[零〇一二两三四五六七八九十百千万亿]+)")


def _parse_chinese_number(value):
    """Parse common Chinese integer spellings used with an explicit counter."""
    total = section = current = 0
    for char in value:
        if char in _CHINESE_DIGITS:
            current = _CHINESE_DIGITS[char]
        elif char in _CHINESE_SMALL_UNITS:
            section += (current or 1) * _CHINESE_SMALL_UNITS[char]
            current = 0
        elif char in _CHINESE_LARGE_UNITS:
            section += current
            total += (section or 1) * _CHINESE_LARGE_UNITS[char]
            section = current = 0
        else:
            return 0
    return total + section + current


def chinese_quantity_values(text):
    """Return written CJK counts when attached to a unit/counter or ordinal marker."""
    values = Counter()
    text = numeric_text(text)
    ordinal_spans = []
    for match in _CHINESE_ORDINAL.finditer(text):
        value = _parse_chinese_number(match.group("number"))
        if value:
            values[str(value)] += 1
            ordinal_spans.append((match.start(), match.end()))
    for match in _CHINESE_QUANTITY.finditer(text):
        if any(start <= match.start() < end for start, end in ordinal_spans):
            continue
        value = _parse_chinese_number(match.group("number"))
        if value:
            values[str(value)] += 1
    return values


def _canonical_decimal(value):
    return format(value.normalize(), "f")


def _scaled_number_value(match):
    number = Decimal(match.group("number").replace(",", ""))
    scale = match.group("scale").lower()
    if scale.endswith("s"):
        scale = scale[:-1]
    return _canonical_decimal(number * Decimal(_SCALE_VALUES[scale]))


def numeric_values(text):
    text = numeric_text(text)
    dates = _date_spans(text)
    values = Counter(iso for _, _, iso in dates)
    scaled_spans = []
    for match in _SCALED_NUMBER.finditer(text):
        if any(
            start <= match.start() and match.end() <= end for start, end, _ in dates
        ):
            continue
        # Chinese unit names such as 千卡 and 千克 begin with a character that is
        # also a magnitude. Do not turn the unit into a 1000x multiplier.
        unit_tail = re.sub(r"^\s*", "", text[match.end() :])
        if match.group("scale") == "千" and unit_tail.startswith(
            ("卡", "克", "米", "升", "瓦", "焦", "帕", "赫", "欧")
        ):
            continue
        try:
            values[_scaled_number_value(match)] += 1
        except (InvalidOperation, KeyError, ValueError):
            continue
        scaled_spans.append((match.start(), match.end()))
    for match in NUMBER.finditer(text):
        if any(
            start <= match.start() and match.end() <= end for start, end, _ in dates
        ):
            continue
        if any(
            start <= match.start() and match.end() <= end for start, end in scaled_spans
        ):
            continue
        values[match.group().replace(",", "").lstrip("+")] += 1
    return values


def numeric_unit_pairs(text):
    text = numeric_text(text)
    pairs = Counter()
    for canonical, names in ALIASES.items():
        for name in set(numeric_text(n) for n in names):
            # Word boundaries apply to Latin aliases; Chinese translation is adjacent.
            # Prevent a short alias (e.g. 毫克) from matching the prefix of a
            # compound unit (毫克/千克, 毫克／千克, 毫克每千克).
            suffix = r"(?![A-Za-z/／每])"
            # PDF line wrapping can separate glyphs in a Chinese unit (纳 米/小 时).
            # Accept whitespace inside that exact alias, never drop the unit check.
            unit_pattern = r"\s*".join(re.escape(c) for c in numeric_text(name))
            for m in re.finditer(
                "(" + NUMBER.pattern + r")\s*" + unit_pattern + suffix, text
            ):
                pairs[(m.group(1).replace(",", "").lstrip("+"), canonical)] += 1
        if canonical == "%":
            for m in re.finditer(r"百分之\s*(" + NUMBER.pattern + ")", text):
                pairs[(m.group(1).replace(",", "").lstrip("+"), canonical)] += 1
    return pairs
