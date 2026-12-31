import concurrent.futures
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from pdf2zh.term_library import (
    Term,
    TermLibrary,
    builtin_library,
    load_library,
    resolve_library,
    term_spans,
    configure_translator,
    library_from_spec,
    main,
)
from pdf2zh.retain_quality import (
    prepare_translation_source,
    restore_protection,
    translate_checked,
    validate_cached_translation,
)


class FakeTranslator:
    def __init__(self, responses=None):
        self.params = {}
        self.calls = []
        self.responses = list(responses or ())

    def add_cache_impact_parameters(self, k, v):
        self.params[k] = v

    def do_translate(self, text):
        self.calls.append(text)
        if self.responses:
            return self.responses.pop(0)
        return text


class TermLibraryTests(unittest.TestCase):
    def test_three_domains_and_no_phantom_hits(self):
        lib = builtin_library()
        self.assertEqual(len(lib.entries), 202)
        self.assertEqual(
            {t.domain for t in lib.entries}, {"biomedical", "chemistry", "ai"}
        )
        rows = lib.report("DNA nanoflower; molecular docking; graph neural networks.")[
            "terms"
        ]
        self.assertEqual(
            [r["target"] for r in rows], ["DNA纳米花", "分子对接", "图神经网络"]
        )
        self.assertEqual(lib.matches("No matched glossary term here."), [])

    def test_input_lists_cannot_mutate_a_running_library(self):
        entries = [Term("test term", "测试术语")]
        lib = TermLibrary(entries)
        fingerprint = lib.fingerprint
        entries.append(Term("other term", "其他术语"))
        self.assertEqual(len(lib.entries), 1)
        self.assertEqual(lib.fingerprint, fingerprint)

    def test_scope_changes_fingerprint_and_active_terms(self):
        bio = builtin_library(["biomedical"])
        self.assertNotEqual(bio.fingerprint, builtin_library(["ai"]).fingerprint)
        self.assertEqual(bio.matches("machine learning"), [])
        with self.assertRaisesRegex(ValueError, "未知术语领域"):
            builtin_library(["unknown"])

    def test_longest_match_keeps_shorter_term_at_another_location(self):
        lib = builtin_library(["ai"])
        rows = lib.matches("convolutional neural networks and neural networks")
        self.assertEqual(
            [r["source"] for r in rows],
            ["convolutional neural networks", "neural networks"],
        )

    def test_nfkc_offsets_whitespace_and_identifier_boundaries(self):
        text = "使用ﬂuorescence  quenching技术"
        spans = term_spans(text, "fluorescence quenching")
        self.assertEqual(text[spans[0][0] : spans[0][1]], "ﬂuorescence  quenching")
        for word in ("maintain", "cAI", "AIs", "αAI", "AI_value"):
            self.assertEqual(term_spans(word, "AI"), [])
        self.assertEqual(term_spans("使用AI技术", "AI"), [(2, 4)])
        self.assertEqual(term_spans("not DNA; dna", "DNA", True), [(4, 7)])

    def test_custom_overrides_are_request_local(self):
        base = builtin_library()
        a = base.merged(TermLibrary((Term("molecular docking", "分子对接分析"),)))
        b = base.merged(TermLibrary((Term("molecular docking", "分子对接计算"),)))

        def run(lib):
            target, _ = translate_checked(
                "Molecular docking.", FakeTranslator(), term_library=lib
            )
            return target

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            targets = list(pool.map(run, [a, b]))
        self.assertEqual(targets, ["分子对接分析.", "分子对接计算."])
        self.assertEqual(base.matches("molecular docking")[0]["target"], "分子对接")

    def test_formula_identity_survives_and_proof_is_library_bound(self):
        lib = builtin_library()
        source = "Molecular docking {v1}."
        target, quality = translate_checked(source, FakeTranslator(), term_library=lib)
        self.assertEqual(target, "分子对接 {v1}.")
        self.assertTrue(
            validate_cached_translation(source, target, quality, term_library=lib)
        )
        changed = lib.merged(TermLibrary((Term("molecular docking", "分子对接计算"),)))
        self.assertFalse(
            validate_cached_translation(source, target, quality, term_library=changed)
        )
        self.assertFalse(validate_cached_translation(source, target, quality))

    def test_custom_identifiers_cannot_match_inside_reserved_markers(self):
        lib = TermLibrary((Term("v100", "样本编号"), Term("b12", "另一编号")))
        text = "{v100} <b12>v100</b12>"
        prepared, mapping, original = lib.protect(text)
        self.assertEqual(prepared, "{v100} <b12>{v1}</b12>")
        self.assertEqual(original, {"{v1}": "v100"})
        translator = configure_translator(FakeTranslator(), lib)
        self.assertEqual(translator.do_translate(text), "{v100} <b12>样本编号</b12>")

    def test_other_directions_do_not_receive_chinese_terms(self):
        lib = builtin_library()
        for direction in [("en", "de"), ("en", "zh-TW"), ("fr", "zh")]:
            self.assertEqual(
                lib.protect("Molecular docking.", *direction),
                ("Molecular docking.", {}, {}),
            )
        p, m, _, _ = prepare_translation_source(
            "Molecular docking.", lang_out="de", term_library=lib
        )
        self.assertEqual(restore_protection(p, m), "Molecular docking.")
        translated = configure_translator(FakeTranslator(), lib, "fr", "zh")
        self.assertEqual(len(translated.term_library.entries), 0)
        self.assertEqual(
            translated.do_translate("Molecular docking."), "Molecular docking."
        )

    def test_chinese_locale_aliases_use_the_same_protection(self):
        lib = builtin_library()
        for lang in ("zh", "zh-CN", "zh_Hans", "简体中文", "Simplified Chinese"):
            p, m, _, _ = prepare_translation_source(
                "Molecular docking.", lang_out=lang, term_library=lib
            )
            self.assertEqual(restore_protection(p, m), "分子对接.")

    def test_custom_json_and_csv_with_bom(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            js = root / "terms.json"
            csv = root / "terms.csv"
            js.write_text(json.dumps({"terms": {"DNA nanoflower": "DNA纳米花结构"}}))
            csv.write_text(
                "source,target,domain,status\nDNA nanoflower,DNA纳米花结构,biomedical,approved\n",
                encoding="utf-8-sig",
            )
            self.assertEqual(
                load_library(js).matches("DNA nanoflower")[0]["target"], "DNA纳米花结构"
            )
            self.assertEqual(
                load_library(csv).matches("DNA nanoflower")[0]["target"],
                "DNA纳米花结构",
            )
            self.assertEqual(resolve_library([], csv).entries[0].origin, "user")

    def test_ecdict_import_stays_advisory(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ecdict.csv"
            path.write_text("word,translation\ndocking,停泊；对接\n", encoding="utf-8")
            lib = load_library(path)
            self.assertEqual(lib.entries[0].status, "candidate")
            self.assertEqual(lib.protect("docking"), ("docking", {}, {}))

    def test_malformed_conflicting_and_foreign_terms_rejected(self):
        bad = [
            {"source": "abc", "target": "{v1}"},
            {"source": "abc\nxyz", "target": "词"},
            {"source": "abc", "target": "词", "case_sensitive": "unknown"},
        ]
        for row in bad:
            with self.assertRaises(ValueError):
                Term.from_row(row)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "terms.json"
            path.write_text(
                json.dumps(
                    {
                        "entries": [
                            {"source": "DNA", "target": "甲"},
                            {"source": "dna", "target": "乙"},
                        ]
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "冲突"):
                load_library(path)
            path.write_text(
                json.dumps(
                    {"source_language": "en", "target_language": "fr", "entries": []}
                )
            )
            with self.assertRaisesRegex(ValueError, "英语"):
                load_library(path)

    def test_marker_loss_or_duplication_is_never_restored_or_cached(self):
        for output in ("译文没有标记", "{v1}{v1}"):
            translator = FakeTranslator()
            translator.do_translate = lambda text: output
            configure_translator(translator, builtin_library())
            with self.assertRaisesRegex(ValueError, "保护标记"):
                translator.do_translate("molecular docking")

    def test_literal_retry_accepts_one_exact_term_and_preserves_native_formula(self):
        from pdf2zh.term_library import TOKEN

        source = "Molecular docking {v17}."
        translator = FakeTranslator(("译文 {v17}.", "分子对接 {v17}."))
        configure_translator(translator, builtin_library(), literal_retry_limit=200)

        translated = translator.do_translate(source)

        self.assertEqual(translated, "分子对接 {v17}.")
        self.assertEqual(translator.calls, ["{v1} {v17}.", source])
        self.assertEqual(TOKEN.findall(translated), ["{v17}"])
        self.assertEqual(translator.params["literal_term_retry_limit"], 200)

    def test_literal_retry_rejects_inexact_terms_and_changed_formula_identity(self):
        from pdf2zh.term_library import ProtectedTokenError

        source = "Molecular docking {v17}."
        for retry in (
            "分子停靠 {v17}.",
            "分子对接和分子对接 {v17}.",
            "只有普通译文 {v17}.",
            "分子对接 {v18}.",
        ):
            with self.subTest(retry=retry):
                translator = FakeTranslator(("译文 {v17}.", retry))
                configure_translator(
                    translator, builtin_library(), literal_retry_limit=200
                )
                with self.assertRaises(ProtectedTokenError):
                    translator.do_translate(source)
                self.assertEqual(translator.calls, ["{v1} {v17}.", source])

    def test_literal_retry_is_not_attempted_after_native_formula_loss(self):
        from pdf2zh.term_library import ProtectedTokenError

        source = "Molecular docking {v17}."
        translator = FakeTranslator(("译文 {v1}.", "分子对接 {v17}."))
        configure_translator(translator, builtin_library(), literal_retry_limit=200)

        with self.assertRaises(ProtectedTokenError):
            translator.do_translate(source)

        self.assertEqual(translator.calls, ["{v1} {v17}."])

    def test_translator_configuration_applies_terms_and_preserves_existing_formula(
        self,
    ):
        translator = configure_translator(FakeTranslator(), builtin_library())
        self.assertEqual(
            translator.do_translate("molecular docking {v1}"), "分子对接 {v1}"
        )
        self.assertNotEqual(translator.calls[-1], "molecular docking {v1}")
        self.assertEqual(
            translator.params["term_library"], builtin_library().fingerprint
        )
        with self.assertRaises(ValueError):
            configure_translator(translator, builtin_library())

    def test_snapshot_drift_rejected_and_legacy_documents_supported(self):
        self.assertIsNone(library_from_spec({}))
        lib = builtin_library(["ai"])
        snapshot = {
            "version": "term-library-1",
            "fingerprint": lib.fingerprint,
            "entries": [t.record() for t in lib.entries],
        }
        self.assertEqual(
            library_from_spec({"term_library": snapshot}).fingerprint, lib.fingerprint
        )
        snapshot["entries"][0]["target"] = "错误译法"
        with self.assertRaisesRegex(ValueError, "快照已变化"):
            library_from_spec({"term_library": snapshot})

    def test_approved_auto_candidates_use_the_selected_library(self):
        from pdf2zh.terminology import approved_terms

        lib = builtin_library(["biomedical"])
        rows = [
            {"source": "molecular docking", "target": "分子对接"},
            {"source": "molecular docking", "target": "机器停泊"},
        ]
        self.assertEqual(approved_terms(rows, term_library=lib), rows[:1])

    def test_cli_export_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "export.json"
            with patch("builtins.print"):
                main(["export", str(path), "--domains", "chemistry"])
            self.assertEqual(len(load_library(path).entries), 67)

    def test_gui_library_search_and_export_include_custom_override(self):
        from pdf2zh.gui import term_library_preview, export_term_library

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "custom.json"
            path.write_text(json.dumps({"molecular docking": "分子对接计算"}))
            summary, rows = term_library_preview(["biomedical"], str(path), "分子对接")
            self.assertIn("78 条可采用", summary)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][:2], ["molecular docking", "分子对接计算"])
            export = Path(export_term_library(["biomedical"], str(path)))
            try:
                self.assertEqual(
                    load_library(export).matches("molecular docking")[0]["target"],
                    "分子对接计算",
                )
            finally:
                export.unlink()

    def test_fast_high_level_passes_the_actual_library_to_stream(self):
        from pdf2zh.high_level import translate

        lib = builtin_library(["ai"])
        seen = []

        def stream(source, **kwargs):
            seen.append(kwargs["term_library"])
            return b"%PDF mono", b"%PDF dual"

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.pdf"
            source.write_bytes(b"%PDF source")
            with patch("pdf2zh.high_level.translate_stream", side_effect=stream):
                translate([str(source)], output=str(root / "out"), term_library=lib)
        self.assertIs(seen[0], lib)

    def test_auto_extraction_keeps_custom_override_over_legacy_curated_term(self):
        from pdf2zh.terminology import extract_terms

        lib = TermLibrary((Term("synthetic lethality", "合成致死作用"),))
        with (
            patch(
                "pdf2zh.terminology.sample_pdf",
                return_value=("Synthetic lethality is important in DNA repair.", {}),
            ),
            tempfile.TemporaryDirectory() as folder,
        ):
            r = extract_terms(
                "source.pdf",
                folder,
                host="",
                model="hy-mt2",
                lang_in="en",
                lang_out="zh",
                chat=lambda text: "其他候选",
                term_library=lib,
            )
        self.assertIn(
            {"source": "Synthetic lethality", "target": "合成致死作用"}, r["terms"]
        )

    def test_gui_batch_passes_custom_library_and_exports_provenance(self):
        import os
        import shutil
        import fitz
        from types import SimpleNamespace
        from pdf2zh.gui import translate_file_live, begin_live_progress
        from pdf2zh.ui_progress import progress_registry
        from pdf2zh.retain_quality import atomic_json

        request = SimpleNamespace(session_hash="term-library-gui-test")
        seen = []
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.pdf"
            custom = root / "terms.json"
            with fitz.open() as doc:
                doc.new_page().insert_text(
                    (40, 80), "Molecular docking is used for virtual screening."
                )
                doc.save(source)
            custom.write_text(json.dumps({"molecular docking": "分子对接计算"}))

            def adapter(source, out, translator, **options):
                lib = options["term_library"]
                seen.append(lib)
                self.assertEqual(
                    lib.matches("Molecular docking")[0]["target"], "分子对接计算"
                )
                mono = out / "mono.pdf"
                dual = out / "dual.pdf"
                shutil.copy2(source, mono)
                shutil.copy2(source, dual)
                atomic_json(
                    out / "quality-report.json",
                    {"export_status": "review_required", "pages": []},
                )
                atomic_json(
                    out / "retain-report.json",
                    {
                        "cache": {"translation_hits": 0},
                        "quality": {"inline_formulas": 0, "warnings": []},
                    },
                )
                return {"mono": mono, "dual": dual}

            old = Path.cwd()
            try:
                os.chdir(root)
                begin_live_progress(request)
                with patch("pdf2zh.retain_backend.translate_retain", adapter):
                    result = translate_file_live(
                        "File",
                        [str(source)],
                        "",
                        "Ollama",
                        "English",
                        "Simplified Chinese",
                        "All",
                        "",
                        "",
                        "1",
                        False,
                        True,
                        "",
                        "retain",
                        "side_by_side",
                        False,
                        "",
                        {},
                        "http://127.0.0.1:11434",
                        "fake-model",
                        "",
                        "",
                        "",
                        "",
                        request,
                        glossary_domains=["biomedical"],
                        glossary_file=str(custom),
                    )
                self.assertEqual(len(seen[0].entries), 78)
                report = next(
                    root.glob("work/runtime/translations/**/采用的术语库.json"), None
                )
                if report is None:
                    report = next(root.rglob("采用的术语库.json"))
                recorded = json.loads(report.read_text())
                self.assertEqual(recorded["fingerprint"], seen[0].fingerprint)
                self.assertIn(
                    "分子对接计算", [row["target"] for row in recorded["terms"]]
                )
                self.assertTrue(result[5]["visible"])
            finally:
                os.chdir(old)
                progress_registry.entries.pop(request.session_hash, None)
