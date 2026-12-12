import asyncio
import csv
import json
import tempfile
import unittest
from pathlib import Path
from string import Template
from threading import Event
from unittest.mock import patch

from pdf2zh.terminology import (
    parse_terms,
    extract_terms,
    glossary_prompt,
    export_glossaries,
    sample_pdf,
    candidate_terms,
)


class TerminologyTests(unittest.TestCase):
    def test_latin_terms_in_chinese_prose_keep_latin_word_boundaries(self):
        from pdf2zh.terminology import occurs_in_source, normalize

        for term, text in [("AI", "这是AI技术"), ("p53", "检测p53表达")]:
            self.assertTrue(occurs_in_source(normalize(term), normalize(text)))
            self.assertEqual(
                parse_terms(json.dumps([{"source": term, "target": "术语"}]), text),
                [{"source": term, "target": "术语"}],
            )
        for text in ("maintain", "AIs", "cAI", "αAI", "éAI"):
            self.assertFalse(occurs_in_source("ai", normalize(text)))

    def test_long_curated_clauses_do_not_suppress_short_glossary_candidates(self):
        from pdf2zh.hy_mt2 import ACADEMIC_TERMS

        source = (
            "The CCNE1 label in a fictional chart is printed next to a control legend that "
            "describes the position and shape of each marker in this generated test dataset."
        )
        calls = []

        def chat(prompt):
            calls.append(prompt)
            return "标准术语"

        with (
            patch.dict(ACADEMIC_TERMS, {source: "合成图例"}),
            patch("pdf2zh.terminology.sample_pdf", return_value=(source, {})),
            tempfile.TemporaryDirectory() as folder,
        ):
            result = extract_terms(
                "paper.pdf",
                folder,
                host="",
                model="hy-mt2",
                lang_in="en",
                lang_out="zh",
                chat=chat,
            )
        self.assertIn("CCNE1", {t["source"] for t in result["terms"]})
        self.assertTrue(all(len(t["source"]) <= 120 for t in result["terms"]))
        self.assertFalse(any(source in call for call in calls))

    def test_candidate_terms_do_not_split_pdf_ligatures_into_false_terms(self):
        text = "Image classiﬁcation uses optical ﬁlters. Image classiﬁcation uses optical ﬁlters."
        terms = candidate_terms(text)
        self.assertIn("Image classification", terms)
        self.assertIn("optical filters", terms)
        self.assertTrue(
            all(
                "classi cation" not in term and "optical lters" not in term
                for term in terms
            )
        )
        self.assertEqual(
            len(
                parse_terms(
                    json.dumps([{"source": t, "target": "术语"} for t in terms]), text
                )
            ),
            len(terms),
        )

    def test_candidate_terms_ranks_repeated_phrases_and_filters_overlap(self):
        text = (
            "Convolutional neural networks use image classification. "
            "Convolutional neural networks improve image classification. "
            "Transfer learning and cross entropy are used."
        )
        terms = candidate_terms(text)
        self.assertIn("Convolutional neural networks", terms)
        self.assertIn("image classification", terms)
        self.assertNotIn("neural networks", terms)
        self.assertNotIn("networks use", terms)

    @patch(
        "pdf2zh.terminology.sample_pdf",
        return_value=(
            "Convolutional neural networks use cross entropy. "
            "Convolutional neural networks support image classification. "
            "Image classification uses cross entropy.",
            {},
        ),
    )
    def test_hy_mt2_translates_grounded_candidate_lines(self, _):
        text = "Convolutional neural networks use cross entropy. Convolutional neural networks support image classification. Image classification uses cross entropy."
        translated = {
            "Convolutional neural networks": "卷积神经网络",
            "cross entropy": "交叉熵",
            "image classification": "图像分类",
        }

        def chat(prompt):
            candidates = prompt.split("：\n", 1)[1].splitlines()
            return "\n".join(translated[item] for item in candidates)

        with tempfile.TemporaryDirectory() as directory:
            result = extract_terms(
                "paper.pdf",
                directory,
                host="",
                model="kaelri/hy-mt2:1.8b",
                lang_in="English",
                lang_out="简体中文",
                chat=chat,
            )
        self.assertEqual(
            {(t["source"].casefold(), t["target"]) for t in result["terms"]},
            {(k.casefold(), v) for k, v in translated.items()},
        )
        self.assertFalse(result["warnings"])

    def test_only_grounded_unique_terms_survive(self):
        text = "Convolutional neural networks use cross entropy."
        answer = (
            "```json\n"
            + json.dumps(
                [
                    {"source": "cross entropy", "target": "交叉熵"},
                    {"source": "Cross Entropy", "target": "重复"},
                    {"source": "hallucinated term", "target": "虚构"},
                    {"source": 123, "target": "错误"},
                ]
            )
            + "\n```"
        )
        self.assertEqual(
            parse_terms(answer, text), [{"source": "cross entropy", "target": "交叉熵"}]
        )
        with self.assertRaises(ValueError):
            parse_terms("not JSON", text)

    @patch(
        "pdf2zh.terminology.sample_pdf",
        return_value=("Synthetic lethality is associated with DNA repair.", {}),
    )
    def test_hy_alias_uses_line_translation_and_standard_term(self, _):
        def chat(prompt):
            self.assertNotIn("JSON 数组", prompt)
            return "\n".join(
                "合成致命性" if term == "synthetic lethality" else "DNA修复"
                for term in prompt.split("：\n", 1)[1].splitlines()
            )

        with tempfile.TemporaryDirectory() as directory:
            result = extract_terms(
                "paper.pdf",
                directory,
                host="",
                model="pdfmathtranslate-hymt2-fast:latest",
                lang_in="en",
                lang_out="zh",
                chat=chat,
            )
        self.assertIn(
            {"source": "synthetic lethality", "target": "合成致死"}, result["terms"]
        )
        self.assertFalse(result["warnings"])

    def test_generated_candidate_does_not_override_builtin_translation(self):
        from pdf2zh.terminology import approved_terms

        terms = [
            {"source": "pyroptosis", "target": "热死亡"},
            {"source": "pyroptosis", "target": "细胞焦亡"},
            {"source": "packed together", "target": "挤在一起"},
        ]
        self.assertEqual(
            approved_terms(terms), [{"source": "pyroptosis", "target": "细胞焦亡"}]
        )

    def test_latin_term_must_not_match_inside_another_word(self):
        self.assertEqual(
            parse_terms(
                json.dumps(
                    [
                        {"source": "AI", "target": "人工智能"},
                    ]
                ),
                "We aim to maintain stable performance.",
            ),
            [],
        )

    def test_literal_dollars_and_placeholders_are_preserved(self):
        result = Template(
            glossary_prompt("", [{"source": "$text model", "target": "$lang_out 模型"}])
        ).safe_substitute(text="E={v1}", lang_in="en", lang_out="zh")
        self.assertIn('"source": "$text model"', result)
        self.assertIn('"target": "$lang_out 模型"', result)
        self.assertIn("E={v1}", result)
        self.assertEqual(glossary_prompt("my prompt", []), "my prompt")

    @patch(
        "pdf2zh.terminology.sample_pdf",
        return_value=("Cross entropy is used as a loss function.", {}),
    )
    def test_failure_is_recorded_and_output_saved(self, _):
        with tempfile.TemporaryDirectory() as directory:
            r = extract_terms(
                "paper.pdf",
                directory,
                host="",
                model="",
                lang_in="en",
                lang_out="zh",
                chat=lambda _: "bad JSON",
            )
            self.assertFalse(r["terms"])
            self.assertIn("提取失败", r["warnings"][0])
            self.assertTrue((Path(directory) / "术语表.json").exists())

    def test_cancellation_is_not_swallowed(self):
        event = Event()
        event.set()
        with self.assertRaises(asyncio.CancelledError):
            extract_terms(
                "missing.pdf",
                ".",
                host="",
                model="",
                lang_in="en",
                lang_out="zh",
                cancel_event=event,
            )

    def test_export_keeps_per_paper_terms_and_escapes_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            results = [
                {
                    "document": "=paper.pdf",
                    "terms": [{"source": "cell", "target": "细胞"}],
                },
                {
                    "document": "paper2.pdf",
                    "terms": [{"source": "cell", "target": "单元格"}],
                },
            ]
            files, rows = export_glossaries(results, directory)
            self.assertEqual(len(rows), 2)
            with open(files[0], encoding="utf-8-sig") as f:
                self.assertEqual(list(csv.reader(f))[1][0], "'=paper.pdf")
            self.assertEqual(json.loads(Path(files[1]).read_text()), results)

    def test_sampling_honors_page_selection(self):
        import fitz

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pdf"
            doc = fitz.open()
            for word in ["FIRST", "SECOND", "THIRD"]:
                doc.new_page().insert_text((72, 72), word)
            doc.save(path)
            doc.close()
            text, coverage = sample_pdf(path, pages=[1])
            self.assertIn("SECOND", text)
            self.assertNotIn("FIRST", text)
            self.assertEqual(coverage["sampled_pages"], [2])


if __name__ == "__main__":
    unittest.main()
