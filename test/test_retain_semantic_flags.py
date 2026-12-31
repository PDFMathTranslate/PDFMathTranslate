"""Synthetic regression cases for cached translation review signals."""

import json
import unittest
from pdf2zh.retain_quality import check_translation, refresh_translation_warnings


class RetainSemanticFlagTests(unittest.TestCase):
    def test_cached_review_does_not_change_the_checked_translation(self):
        cases = (
            (
                "The display may flicker.",
                "显示器会闪烁。",
                ["uncertainty_requires_review"],
            ),
            (
                "The lamp works only if the switch is closed.",
                "开关闭合时灯可以工作。",
                ["exclusive_condition_requires_review"],
            ),
            ("The device could record changes.", "设备能够记录变化。", []),
        )
        for source, target, expected in cases:
            with self.subTest(source=source):
                row = {
                    "source": source,
                    "target": target,
                    "warnings": ["negation_requires_review"],
                    "errors": [],
                }
                original = {"warnings": row["warnings"][:], "checked_chunks": [row]}
                before = json.dumps(original, sort_keys=True)
                refreshed = refresh_translation_warnings(source, target, original)
                self.assertEqual(refreshed["warnings"], expected)
                self.assertEqual(refreshed["checked_chunks"][0]["warnings"], expected)
                self.assertEqual(refreshed["checked_chunks"][0]["source"], source)
                self.assertEqual(refreshed["checked_chunks"][0]["target"], target)
                self.assertEqual(json.dumps(original, sort_keys=True), before)

    def test_nenggou_is_only_an_ability_cue(self):
        self.assertEqual(
            check_translation(
                "The process could direct energy transfer.", "该过程能够引导能量转移。"
            ),
            ([], []),
        )
        for modal in ("may", "might", "probably"):
            with self.subTest(modal=modal):
                self.assertIn(
                    "uncertainty_requires_review",
                    check_translation(
                        f"The process {modal} improve activity.", "该过程能够提高活性。"
                    )[1],
                )
        self.assertIn(
            "uncertainty_requires_review",
            check_translation(
                "The process could direct energy transfer.", "该过程引导能量转移。"
            )[1],
        )
        self.assertIn(
            "uncertainty_requires_review",
            check_translation(
                "The process may improve activity. The control changed.",
                "该过程能够提高活性。对照可能发生变化。",
            )[1],
        )

    def test_additive_cue_never_hides_lost_negation(self):
        self.assertIn(
            "negation_requires_review",
            check_translation(
                "The sensor not only worked but did not bind the control.",
                "传感器不仅有效，还结合了对照。",
            )[1],
        )
        self.assertIn(
            "additive_relation_requires_review",
            check_translation(
                "The sensor not only worked but also improved sensitivity.",
                "传感器有效。",
            )[1],
        )
