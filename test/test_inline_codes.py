import unittest

from pdf2zh.inline_codes import retry_inline_codes


class RetryInlineCodesTests(unittest.TestCase):
    def test_fullwidth_brackets_and_digits_are_decoded(self):
        source = "Formula {v12} and citation {v2}."

        translated = retry_inline_codes(
            source,
            lambda text: "公式［８９０００１］以及引文［８９０００２］。",
        )

        self.assertEqual(translated, "公式{v12}以及引文{v2}。")

    def test_repeated_source_token_gets_distinct_aliases(self):
        source = "Before {v7}, then after {v7}."
        alternate_sources = []

        def translate(text):
            alternate_sources.append(text)
            return "前文[890001]，后文[890002]。"

        translated = retry_inline_codes(source, translate)

        self.assertEqual(translated, "前文{v7}，后文{v7}。")
        self.assertEqual(alternate_sources, ["Before [890001], then after [890002]."])

    def test_whole_name_and_adjacent_code_restore_their_original_spans(self):
        source = "The Mu{v2}ller scan used {v1} at 3 units."

        def translate(text):
            self.assertEqual(text, "The [890001] scan used [890002] at 3 units.")
            return "用［８９０００１］测量 [890002]，共3个单位。"

        self.assertEqual(
            retry_inline_codes(source, translate, whole_names=True),
            "用Mu{v2}ller测量 {v1}，共3个单位。",
        )
        self.assertIsNone(
            retry_inline_codes(source, lambda _: "[890002][890001]", whole_names=True)
        )

    def test_whole_name_mode_skips_standalone_markers(self):
        self.assertIsNone(
            retry_inline_codes("Use {v2} here.", self.fail, whole_names=True)
        )

    def test_missing_extra_or_reordered_aliases_are_rejected(self):
        source = "First {v1}, second {v2}."
        invalid_outputs = (
            "译文[890001]。",  # missing one alias
            "译文[890001][890002][890003]。",  # unknown extra alias
            "译文[890002][890001]。",  # reordered identities
        )

        for output in invalid_outputs:
            with self.subTest(output=output):
                self.assertIsNone(retry_inline_codes(source, lambda _: output))


if __name__ == "__main__":
    unittest.main()
