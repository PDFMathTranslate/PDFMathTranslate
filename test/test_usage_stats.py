"""Tests for token consumption / character statistics (issue #940)."""

import unittest
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock, patch

from pdf2zh import cache
from pdf2zh.config import ConfigManager
from pdf2zh.translator import BaseTranslator, OpenAIlikedTranslator
from pdf2zh.usage import (
    TokenCounter,
    TranslationStats,
    extract_usage_counts,
    get_token_count,
)


class CountingTranslator(BaseTranslator):
    name = "counting_test"

    def do_translate(self, text):
        self._record_token_usage(prompt_tokens=10, completion_tokens=5)
        return f"译:{text}"


class TestTranslationStats(unittest.TestCase):
    def test_add_tokens_defaults_total(self):
        stats = TranslationStats()
        stats.add_tokens(prompt_tokens=10, completion_tokens=5)
        self.assertEqual(stats.prompt_tokens, 10)
        self.assertEqual(stats.completion_tokens, 5)
        self.assertEqual(stats.total_tokens, 15)

    def test_add_translation_and_cache_hit(self):
        stats = TranslationStats()
        stats.add_translation("hello", "你好")
        stats.record_cache_hit("hello", "你好")
        self.assertEqual(stats.requests, 1)
        self.assertEqual(stats.cache_hits, 1)
        self.assertEqual(stats.source_chars, 10)
        self.assertEqual(stats.translated_chars, 4)

    def test_merge_and_snapshot_are_independent(self):
        stats = TranslationStats()
        stats.add_tokens(10, 5, 15)
        snap = stats.snapshot()
        stats.add_tokens(1, 1, 2)
        self.assertEqual(snap.total_tokens, 15)
        other = TranslationStats()
        other.merge(snap)
        self.assertEqual(other.to_dict()["total_tokens"], 15)

    def test_to_dict_keys(self):
        stats = TranslationStats()
        stats.add_translation("ab", "cd")
        result = stats.to_dict()
        self.assertEqual(result["source_chars"], 2)
        self.assertEqual(result["translated_chars"], 2)
        self.assertEqual(result["total_tokens"], 0)

    def test_token_counter_value(self):
        counter = TokenCounter()
        counter.inc(7)
        self.assertEqual(counter.value, 7)
        self.assertEqual(int(counter), 7)
        self.assertEqual(get_token_count(SimpleNamespace(token_count=counter), "token_count"), 7)
        self.assertEqual(get_token_count(SimpleNamespace(token_count=3), "token_count"), 3)
        self.assertEqual(get_token_count(SimpleNamespace(), "token_count"), 0)

    def test_extract_usage_counts_openai_object(self):
        response = SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        )
        counts = extract_usage_counts(response)
        self.assertEqual(counts["total_tokens"], 15)
        self.assertEqual(counts["prompt_tokens"], 10)

    def test_extract_usage_counts_dict_and_ollama(self):
        counts = extract_usage_counts({"usage": {"prompt_tokens": 3, "completion_tokens": 2}})
        self.assertEqual(counts["total_tokens"], 5)
        ollama = SimpleNamespace(prompt_eval_count=20, eval_count=8, usage=None)
        counts = extract_usage_counts(ollama)
        self.assertEqual(counts["prompt_tokens"], 20)
        self.assertEqual(counts["completion_tokens"], 8)

    def test_extract_usage_counts_none(self):
        self.assertIsNone(extract_usage_counts(SimpleNamespace(choices=[])))
        self.assertIsNone(extract_usage_counts(None))


class TestTranslatorUsageRecording(unittest.TestCase):
    def setUp(self):
        self.test_db = cache.init_test_db()

    def tearDown(self):
        cache.clean_test_db(self.test_db)

    def test_translate_counts_chars_tokens_and_cache_hits(self):
        translator = CountingTranslator("en", "zh", "test", False)
        translator.translate("hello")
        stats = translator.get_usage_stats()
        self.assertEqual(stats.requests, 1)
        self.assertEqual(stats.source_chars, 5)
        self.assertEqual(stats.translated_chars, len("译:hello"))
        self.assertEqual(stats.total_tokens, 15)
        self.assertEqual(translator.token_count.value, 15)
        self.assertEqual(translator.prompt_token_count.value, 10)
        self.assertEqual(translator.completion_token_count.value, 5)

        # Second call is served from cache: chars count, tokens/requests do not.
        translator.translate("hello")
        stats = translator.get_usage_stats()
        self.assertEqual(stats.requests, 1)
        self.assertEqual(stats.cache_hits, 1)
        self.assertEqual(stats.source_chars, 10)
        self.assertEqual(stats.total_tokens, 15)

    def test_reset_usage_stats(self):
        translator = CountingTranslator("en", "zh", "test", False)
        translator.translate("hello")
        translator.reset_usage_stats()
        self.assertEqual(translator.token_count.value, 0)
        self.assertEqual(translator.get_usage_stats().total_tokens, 0)


def _openailiked(envs_extra=None):
    ConfigManager.clear()
    envs = {
        "OPENAILIKED_BASE_URL": "https://api.openailiked.com",
        "OPENAILIKED_API_KEY": "test_api_key",
        "OPENAILIKED_MODEL": "test_model",
    }
    envs.update(envs_extra or {})
    return OpenAIlikedTranslator(lang_in="en", lang_out="zh", model=None, envs=envs)


def _mock_response(content="你好", prompt=10, completion=5):
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = content
    response.usage.prompt_tokens = prompt
    response.usage.completion_tokens = completion
    response.usage.total_tokens = prompt + completion
    return response


class TestOpenAITranslatorUsage(unittest.TestCase):
    def setUp(self):
        self.test_db = cache.init_test_db()

    def tearDown(self):
        cache.clean_test_db(self.test_db)

    def test_non_streaming_records_usage(self):
        translator = _openailiked()
        with mock.patch.object(translator, "client") as client:
            client.chat.completions.create.return_value = _mock_response()
            result = translator.translate("hello")
            self.assertEqual(result, "你好")
            call_kwargs = client.chat.completions.create.call_args[1]
            self.assertNotIn("stream_options", call_kwargs)
        stats = translator.get_usage_stats()
        self.assertEqual(stats.prompt_tokens, 10)
        self.assertEqual(stats.completion_tokens, 5)
        self.assertEqual(stats.total_tokens, 15)
        self.assertEqual(translator.token_count.value, 15)

    def test_streaming_records_usage_from_final_chunk(self):
        translator = _openailiked({"OPENAILIKED_STREAM": "true"})

        def make_chunk(content, usage=None):
            chunk = MagicMock()
            chunk.choices = [MagicMock()]
            chunk.choices[0].delta.content = content
            chunk.usage = usage
            return chunk

        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        chunks = [make_chunk("你"), make_chunk("好"), make_chunk(None, usage=usage)]
        with mock.patch.object(translator, "client") as client:
            client.chat.completions.create.return_value = iter(chunks)
            result = translator.translate("hello")
            self.assertEqual(result, "你好")
            call_kwargs = client.chat.completions.create.call_args[1]
            self.assertEqual(call_kwargs["stream_options"], {"include_usage": True})
        stats = translator.get_usage_stats()
        self.assertEqual(stats.total_tokens, 15)
        self.assertEqual(translator.token_count.value, 15)


class TestKernelResultUsage(unittest.TestCase):
    def test_translate_result_defaults_and_from_stats(self):
        from pdf2zh.kernel.protocol import TranslateResult

        result = TranslateResult()
        self.assertEqual(result.total_tokens, 0)
        self.assertEqual(result.token_usage["total_tokens"], 0)

        stats = TranslationStats()
        stats.add_tokens(10, 5, 15)
        stats.add_translation("hello", "你好世界")
        result = TranslateResult.from_stats(stats)
        self.assertEqual(result.total_tokens, 15)
        self.assertEqual(result.source_chars, 5)
        self.assertEqual(result.translated_chars, 4)
        self.assertEqual(result.total_valid_character_count, 5)
        self.assertEqual(result.total_valid_text_token_count, 15)

    @patch("pdf2zh.high_level.translate")
    def test_legacy_kernel_fills_token_fields(self, mock_translate):
        from pdf2zh.kernel.legacy import LegacyKernel
        from pdf2zh.kernel.protocol import TranslateRequest

        def fake_translate(**kwargs):
            stats_list = kwargs["usage_stats"]
            stats = TranslationStats()
            stats.add_tokens(10, 5, 15)
            stats.add_translation("hello", "你好")
            stats_list.append(stats)
            return [("/tmp/mono.pdf", "/tmp/dual.pdf")]

        mock_translate.side_effect = fake_translate

        results = LegacyKernel().translate(
            TranslateRequest(files=["test.pdf"], ultrafast=True)
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].total_tokens, 15)
        self.assertEqual(results[0].prompt_tokens, 10)
        self.assertEqual(results[0].source_chars, 5)
        self.assertEqual(results[0].translated_chars, 2)

    def test_precise_kernel_results_from_data(self):
        from pdf2zh.kernel.precise import PreciseKernel

        results = PreciseKernel._results_from_data(
            {
                "time_cost": 2.5,
                "results": [
                    {
                        "mono_pdf": "/tmp/mono.pdf",
                        "dual_pdf": "/tmp/dual.pdf",
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                        "source_chars": 42,
                    }
                ],
            }
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].total_tokens, 15)
        self.assertEqual(results[0].source_chars, 42)
        self.assertAlmostEqual(results[0].time_cost, 2.5)


if __name__ == "__main__":
    unittest.main()
