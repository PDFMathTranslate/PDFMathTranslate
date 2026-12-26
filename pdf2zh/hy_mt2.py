"""Bounded HY-MT2 inference and source-matched academic terminology."""

import re
import unicodedata

OPTIONS = {
    "temperature": 0.2,
    "top_p": 0.6,
    "top_k": 20,
    "repeat_penalty": 1.05,
    "num_ctx": 8192,
    "num_predict": 4096,
    "seed": 42,
}
ACADEMIC_PROMPT = (
    "将以下学术文本翻译成$lang_out，只输出译文。使用规范术语，"
    "逐句保留条件、否定和不确定性，核对主语及动作方向；方法步骤不得颠倒加样对象或顺序。"
    "描述分子或蛋白质相互作用时，保留每个参与者及其关系；between A and B 应译为 A 与 B 之间，不得误解为人群之间。"
    "不增删事实；原样保留药名、基因名和编号中的连字符，以及数值、单位、"
    "公式占位符 {v*} 和 <b*> 标签。\n\n$text"
)
ACADEMIC_TERMS = {
    "synthetic lethality": "合成致死",
    "homologous recombination": "同源重组",
    "surface functional groups": "表面官能团",
    "reactive oxygen species": "活性氧",
    "fluorescence quantum yield": "荧光量子产率",
    "dissociation constant": "解离常数",
    "molecular tether": "分子系链",
    "single-tether formation": "单条系链的形成",
    "tethered molecule": "系链连接的分子",
    "sample construct": "样本构建体",
    "pre-incubated with the sample construct": "预先与样本构建体孵育",
    "run-off transcription": "体外径流转录",
    "novobiocin": "新生霉素",
    "Mg-pyrophosphate": "焦磷酸镁",
    "spermidine": "亚精胺",
    "optical traps": "光阱",
    "optical trap": "光阱",
    "trap distance": "光阱间距",
    "trap stiffnesses": "光阱刚度",
    "protein-protein interaction": "蛋白质相互作用",
    "causality": "因果关系",
    "off-target effects": "脱靶效应",
    "in vitro": "体外",
    "in vivo": "体内",
    "cell viability": "细胞存活率",
}


def is_hy_mt2(model):
    return "hymt2" in model.lower().replace("-", "").replace("_", "")


def source_terms(text, lang_out, *, term_library=None):
    if lang_out.casefold().replace("_", "-") not in {
        "zh",
        "zh-cn",
        "zh-hans",
        "简体中文",
        "simplified chinese",
    }:
        return []
    # PDFs and copied abstracts may use compatibility ligatures (ﬁ/ﬂ) while
    # the terminology list uses ordinary Latin letters. Normalize both sides
    # before matching so the glossary works across extraction pipelines.
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text))
    normalized_terms = {
        unicodedata.normalize("NFKC", source): target
        for source, target in ACADEMIC_TERMS.items()
    }
    matches = [
        {"source": source, "target": target}
        for source, target in normalized_terms.items()
        if re.search(r"(?<!\w)" + re.escape(source) + r"(?!\w)", text, re.I)
    ]

    def occurrences(source):
        pattern = re.compile(r"(?<!\w)" + re.escape(source) + r"(?!\w)", re.I)
        return [(match.start(), match.end()) for match in pattern.finditer(text)]

    spans = {term["source"]: occurrences(term["source"]) for term in matches}
    ordered = sorted(matches, key=lambda term: len(term["source"]), reverse=True)
    selected = []
    selected_spans = []
    for term in ordered:
        own = spans[term["source"]]
        uncovered = [
            (start, end)
            for start, end in own
            if not any(
                parent_start <= start and end <= parent_end
                for parent_start, parent_end in selected_spans
            )
        ]
        if uncovered:
            selected.append(term)
            selected_spans.extend(own)
    if term_library is not None:
        extra = term_library.report(text, lang_out=lang_out)["terms"]
        by_source = {t["source"].casefold(): t for t in selected}
        by_source.update(
            {
                t["source"].casefold(): {"source": t["source"], "target": t["target"]}
                for t in extra
            }
        )
        selected = list(by_source.values())
    return selected


def academic_prompt(text, lang_out, *, term_library=None):
    from string import Template

    terms = source_terms(text, lang_out, term_library=term_library)
    prompt = Template(ACADEMIC_PROMPT).safe_substitute(lang_out=lang_out, text=text)
    if terms:
        glossary = "；".join(f"{t['source']}→{t['target']}" for t in terms)
        head, body = prompt.split("\n\n", 1)
        prompt = head + "\n术语：" + glossary + "\n\n" + body
    return prompt
