import importlib
import sys
import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch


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


def test_babeldoc_cli_passes_custom_prompt_to_translator(tmp_path):
    from pdf2zh.pdf2zh import main

    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("Translate: ${text}", encoding="utf-8")

    async def no_translation(config):
        yield {"type": "progress"}

    with (
        patch("pdf2zh.doclayout.OnnxModel.load_available"),
        patch("pdf2zh.high_level.download_remote_fonts"),
        patch("pdf2zh.translator.OpenAITranslator") as translator,
        patch.dict(
            sys.modules,
            {
                "babeldoc.high_level": Mock(async_translate=no_translation),
                "babeldoc.main": Mock(
                    create_progress_handler=Mock(return_value=(nullcontext(), Mock()))
                ),
                "babeldoc.translation_config": Mock(),
            },
        ),
    ):
        translator.name = "openai"
        assert (
            main(
                [
                    "input.pdf",
                    "--babeldoc",
                    "--service",
                    "openai",
                    "--prompt",
                    str(prompt_file),
                ]
            )
            == 0
        )

    prompt = translator.call_args.kwargs["prompt"]
    assert prompt.substitute(text="Hello") == "Translate: Hello"


if __name__ == "__main__":
    unittest.main()
