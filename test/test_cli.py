import importlib
import sys
import unittest
from unittest.mock import MagicMock, patch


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


class TestBabelDocPages(unittest.TestCase):
    def test_forwards_original_page_selection(self):
        cli = importlib.import_module("pdf2zh.pdf2zh")
        config = MagicMock()
        translator = MagicMock()
        translator.GoogleTranslator.name = "google"
        modules = {
            "babeldoc.high_level": MagicMock(),
            "babeldoc.main": MagicMock(),
            "babeldoc.translation_config": MagicMock(TranslationConfig=config),
            "pdf2zh.high_level": MagicMock(),
            "pdf2zh.translator": translator,
        }
        modules["babeldoc.main"].create_progress_handler.return_value = (
            MagicMock(),
            MagicMock(),
        )
        with patch.dict(sys.modules, modules):
            for pages in ("12", "1-3", "1,3", None):
                with self.subTest(pages=pages):
                    args = ["paper.pdf", "--babeldoc"]
                    if pages is not None:
                        args.extend(["--pages", pages])
                    cli.yadt_main(cli.parse_args(args))
                    self.assertEqual(config.call_args.kwargs["pages"], pages)


if __name__ == "__main__":
    unittest.main()
