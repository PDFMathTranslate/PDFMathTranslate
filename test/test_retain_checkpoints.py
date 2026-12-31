# Local regression coverage for resumable chunks and audited renderer caches.
from pathlib import Path
import json, tempfile, unittest
from threading import Event
from unittest.mock import patch
from pdf2zh.retain_quality import translate_checked, ModelCoolingRequired
from pdf2zh.retain_backend import _run_renderer

from test.retain_test_helpers import fake_renderer_paths


class Checkpoints(unittest.TestCase):
    def test_pause_resumes_only_complete_checked_chunks(self):
        with tempfile.TemporaryDirectory() as d:
            event = Event()
            calls = []

            class T:
                chunk_checkpoint = Path(d)
                read_chunk_cache = True
                resource_warning_event = event

                def translate(self, text):
                    calls.append(text)
                    event.set()
                    return "细胞在治疗后仍然存活。" * text.count("Cells")

            samples = [
                "sample"
                + "".join(chr(97 + (i // 26) % 26) for _ in [0])
                + chr(97 + i % 26)
                for i in range(50)
            ]
            source = " ".join(
                f"Cells survived after treatment in {sample}." for sample in samples
            )
            with self.assertRaises(ModelCoolingRequired):
                translate_checked(source, T())
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(list(Path(d).glob("*.json"))), 1)
            event.clear()
            T.resource_warning_event = None
            target, q = translate_checked(source, T())
            self.assertEqual(q["chunk_cache_hits"], 1)
            self.assertEqual(q["retries"], 0)
            self.assertEqual(q["requests"], q["chunks"] - 1)

    def test_scientific_compounds_survive_line_wrapping(self):
        from pdf2zh.retain_backend import join_source_lines

        self.assertEqual(
            join_source_lines(
                "English-\nto-German transduc-\ntion off-\ntarget dl-3-n-\nbutylphthalide"
            ),
            "English-to-German transduction off-target dl-3-n-butylphthalide",
        )

    def test_native_formula_ledger_uses_authoritative_positions(self):
        import fitz
        from pdf2zh.retain_audit import document_quality

        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "source.pdf"
            layer = Path(d) / "layer.pdf"
            with fitz.open() as doc:
                doc.new_page().insert_text((20, 40), "Formula")
                doc.save(source)
            with fitz.open() as doc:
                doc.new_page().insert_text((20, 40), "x")
                doc.save(layer)
            item = {
                "item_id": "p0",
                "source_text": "x {v1}",
                "translated_text": "x {v1}",
                "bbox": [20, 25, 150, 50],
                "inline_math": [{"asset": "native.svg", "bbox": [30, 30, 42, 42]}],
            }
            node = {
                "node_id": "n",
                "page": 1,
                "paragraph_id": "p0",
                "disposition": "translate",
                "original": "x",
                "bbox": item["bbox"],
            }
            spec = {
                "source": str(source),
                "pages": {"0": [item]},
                "ledger": {"nodes": [node]},
            }
            blocks = {
                0: [
                    {
                        "paragraph_id": "p0",
                        "content_bbox": item["bbox"],
                        "cover_bbox": item["bbox"],
                    }
                ]
            }
            q = document_quality(
                spec,
                {0: (str(layer), 0)},
                blocks,
                formula_positions={"native.svg": [[30, 30, 42, 42]]},
            )
            self.assertFalse(q["hard_failure"])
            self.assertEqual(q["ledger"]["nodes"][0]["status"], "translated")

    def test_renderer_cache_checks_bytes_and_config(self):
        import fitz

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "source.pdf"
            calls = []
            with fitz.open() as doc:
                doc.new_page()
                doc.save(source)

            def render(spec, out, cancel):
                calls.append(True)
                for kind in ("mono", "dual"):
                    with fitz.open() as doc:
                        doc.new_page()
                        doc.save(spec[kind])
                (out / "quality-report.json").write_text(
                    json.dumps({"pages": [], "hard_failure": False})
                )

            spec = {
                "source": str(source),
                "pages": {},
                "selected_pages": [0],
                "dual_layout": "side_by_side",
            }
            with (
                patch(
                    "pdf2zh.retain_backend.runtime_paths",
                    return_value=fake_renderer_paths(root),
                ),
                patch("pdf2zh.retain_backend.cache_root", return_value=root / "cache"),
                patch(
                    "pdf2zh.retain_backend._run_renderer_uncached", side_effect=render
                ),
            ):
                for run in ("a", "b"):
                    out = root / run
                    out.mkdir()
                    spec.update(mono=str(out / "mono.pdf"), dual=str(out / "dual.pdf"))
                    _run_renderer(spec, out, None)
                self.assertEqual(len(calls), 1)
                cached = next((root / "cache/renders").rglob("mono.pdf"))
                cached.write_bytes(b"corrupt")
                out = root / "c"
                out.mkdir()
                spec.update(mono=str(out / "mono.pdf"), dual=str(out / "dual.pdf"))
                _run_renderer(spec, out, None)
                self.assertEqual(len(calls), 2)
                out = root / "e"
                out.mkdir()
                spec.update(
                    mono=str(out / "mono.pdf"),
                    dual=str(out / "dual.pdf"),
                    dual_layout="alternating",
                )
                _run_renderer(spec, out, None)
                self.assertEqual(len(calls), 3)


if __name__ == "__main__":
    unittest.main()
