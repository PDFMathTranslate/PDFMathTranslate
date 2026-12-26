import importlib
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch


class TestCliVersion(unittest.TestCase):
    def setUp(self):
        for module_name in [
            "pdf2zh",
            "pdf2zh.pdf2zh",
            "pdf2zh.high_level",
            "pdf2zh.doclayout",
        ]:
            sys.modules.pop(module_name, None)

    def tearDown(self):
        self.setUp()

    def test_importing_package_does_not_eagerly_load_translation_pipeline(self):
        pkg = importlib.import_module("pdf2zh")

        self.assertEqual(pkg.__version__, "1.9.12")
        self.assertNotIn("pdf2zh.high_level", sys.modules)

    def test_version_flag_exits_before_loading_heavy_modules(self):
        cli = importlib.import_module("pdf2zh.pdf2zh")

        self.assertNotIn("pdf2zh.high_level", sys.modules)
        self.assertNotIn("pdf2zh.doclayout", sys.modules)

        with self.assertRaises(SystemExit) as exit_context:
            cli.main(["-v"])

        self.assertEqual(exit_context.exception.code, 0)
        self.assertNotIn("pdf2zh.high_level", sys.modules)
        self.assertNotIn("pdf2zh.doclayout", sys.modules)


class TestCliBabeldoc(unittest.TestCase):
    def test_cli_uses_shared_layout_compatibility_and_no_watermark_mode(self):
        from babeldoc.translation_config import WatermarkOutputMode
        from pdf2zh.pdf2zh import parse_args, yadt_main

        async def translate(config):
            layout_context.return_value.__enter__.assert_called_once()
            yield {
                "type": "finish",
                "translate_result": SimpleNamespace(
                    original_pdf_path="source.pdf",
                    total_seconds=0.1,
                    mono_pdf_path="mono.pdf",
                    dual_pdf_path="dual.pdf",
                ),
            }

        args = parse_args(["--babeldoc", "-s", "google", "-p", "1,3-4", "source.pdf"])
        rotation = SimpleNamespace(input_file="work/source.pdf")
        with (
            patch("babeldoc.high_level.init"),
            patch("babeldoc.high_level.async_translate", translate),
            patch(
                "babeldoc.main.create_progress_handler",
                return_value=(nullcontext(), lambda event: None),
            ),
            patch(
                "babeldoc.translation_config.TranslationConfig",
                return_value=SimpleNamespace(debug=False),
            ) as config,
            patch(
                "pdf2zh.babeldoc_rotation.babeldoc_rotation_work",
                return_value=nullcontext(rotation),
            ) as prepare_rotation,
            patch(
                "pdf2zh.local_backends.babeldoc_layout_compatibility"
            ) as layout_context,
            patch("pdf2zh.high_level.download_remote_fonts"),
            patch("pdf2zh.translator.GoogleTranslator") as translator,
        ):
            translator.name = "google"
            self.assertEqual(yadt_main(args), 0)

        prepare_rotation.assert_called_once_with("source.pdf", [0, 2, 3])
        layout_context.assert_called_once_with("work/source.pdf", rotation=rotation)
        layout_context.return_value.__exit__.assert_called_once_with(None, None, None)
        self.assertEqual(config.call_args.kwargs["input_file"], "work/source.pdf")
        self.assertEqual(config.call_args.kwargs["pages"], "1,3-4")
        self.assertIs(
            config.call_args.kwargs["watermark_output_mode"],
            WatermarkOutputMode.NoWatermark,
        )


if __name__ == "__main__":
    unittest.main()
