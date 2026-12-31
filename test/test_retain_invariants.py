import unittest

from pdf2zh.retain_invariants import (
    numeric_unit_pairs,
    numeric_values,
    chinese_quantity_values,
)
from pdf2zh.retain_quality import check_translation


class NumericInvariantTests(unittest.TestCase):
    def test_hyphen_between_range_values_is_not_a_negative_sign(self):
        self.assertEqual(numeric_values("90%-95%"), numeric_values("90–95%"))
        self.assertEqual(
            check_translation("Activity remained at 90–95%.", "活性维持在90%-95%。")[0],
            [],
        )
        self.assertEqual(numeric_unit_pairs("90%-95%")[("95", "%")], 1)

    def test_pdf_line_wrap_inside_unit_keeps_numeric_association(self):
        self.assertEqual(
            numeric_unit_pairs("在675纳米处等待24小时。"),
            numeric_unit_pairs("在675 纳 米处等待24 小 时。"),
        )
        self.assertEqual(
            numeric_unit_pairs("10 mg/kg"), numeric_unit_pairs("10 mg/ kg")
        )
        self.assertNotEqual(
            numeric_unit_pairs("675 纳 米"), numeric_unit_pairs("695 纳 米")
        )

    def test_chinese_compound_unit_is_not_double_counted_as_mass(self):
        expected = numeric_unit_pairs("10 mg/kg")
        self.assertEqual(numeric_unit_pairs("10毫克/千克"), expected)
        self.assertEqual(numeric_unit_pairs("10毫克／千克"), expected)
        self.assertEqual(numeric_unit_pairs("10毫克每千克"), expected)
        self.assertEqual(numeric_unit_pairs("10毫克每公斤"), expected)
        self.assertEqual(numeric_unit_pairs("10毫克/公斤"), expected)
        self.assertEqual(sum(expected.values()), 1)

    def test_chinese_compact_figure_and_sample_lists_are_not_decimals(self):
        for source, target in (
            ("Samples 1,2 were detected.", "样本1,2被检测到。"),
            ("Channels 1,2 were recorded.", "通道1，2被记录。"),
            ("Figures 3,4 show the result.", "图3，4显示了结果。"),
        ):
            with self.subTest(source=source):
                self.assertEqual(numeric_values(source), numeric_values(target))
                self.assertEqual(check_translation(source, target)[0], [])
        self.assertEqual(numeric_values("数值1,2"), {"1.2": 1})

    def test_real_negative_values_remain_signed(self):
        self.assertEqual(numeric_values("Stored at −5°C."), {"-5": 1})
        self.assertTrue(check_translation("Stored at −5°C.", "储存在5°C。")[0])
        self.assertEqual(
            check_translation("Stored at −5°C.", "储存在-5摄氏度。")[0], []
        )

    def test_whitespace_after_pdf_minus_sign_keeps_value_negative(self):
        source = "ΔR(x) = 0.1271C(x)−0.0362."
        rendered = "ΔR(x) = 0.1271C(x) − 0.0362."
        self.assertEqual(numeric_values(source), numeric_values(rendered))
        self.assertEqual(check_translation(source, rendered)[0], [])
        self.assertTrue(check_translation(source, "ΔR(x) = 0.1271C(x) + 0.0362.")[0])

    def test_pdf_control_glyph_before_digit_is_a_minus_sign(self):
        source = "charge from \x021 to +1"
        self.assertEqual(numeric_values(source), numeric_values("charge from −1 to +1"))
        self.assertEqual(check_translation(source, "电荷从−1变为+1。")[0], [])

    def test_european_decimal_comma_matches_decimal_point(self):
        self.assertEqual(numeric_values("0,01"), numeric_values("0.01"))
        self.assertEqual(
            check_translation("buffer at 0,01 M", "缓冲液浓度为0.01 M")[0], []
        )

    def test_doi_registrant_split_by_pdf_line_wrap_is_not_number_damage(self):
        source = "https://doi.org/10.1038/synthetic-geometry.2026"
        rendered = "https://doi.org/10.\n1038/synthetic-geometry.2026"
        self.assertEqual(numeric_values(source), numeric_values(rendered))
        self.assertEqual(check_translation(source, rendered)[0], [])
        self.assertNotEqual(
            numeric_values(source),
            numeric_values("https://doi.org/10.1040/synthetic-geometry.2026"),
        )

    def test_compact_superscript_citation_pairs_after_sentence_period_are_not_decimals(
        self,
    ):
        for source, target in (
            ("captured from the cell lysate.4,5", "从细胞裂解物中提取。4,5"),
            (
                "colour change (Fig. 1B).6,7 To understand this",
                "颜色变化(图1B)。6,7 为了理解",
            ),
            (
                "protection and food security.1,2 However, targeting",
                "作物保护和粮食安全。1,2 然而,针对",
            ),
            (
                "intracellular antibodies is ongoing.13,14",
                "细胞内抗体仍在进行中。13,14",
            ),
        ):
            with self.subTest(source=source):
                self.assertEqual(numeric_values(source), numeric_values(target))
                self.assertEqual(check_translation(source, target)[0], [])

    def test_compact_multi_digit_citations_at_sentence_or_block_end_are_not_decimals(
        self,
    ):
        for source, target in (
            ("permeability now seen.75,76", "目前可见的渗透性为75,76。"),
            ("data are described.101,104.", "数据见文献101,104。"),
        ):
            with self.subTest(source=source):
                self.assertEqual(numeric_values(source), numeric_values(target))
                self.assertEqual(check_translation(source, target)[0], [])

    def test_compact_single_digit_citations_at_sentence_end_are_not_decimals(self):
        source = "The effect is described in refs. 1,2."
        target = "该效应见文献1和2。"
        self.assertEqual(numeric_values(source), numeric_values(target))
        self.assertEqual(check_translation(source, target)[0], [])

    def test_compact_sample_and_figure_number_lists_are_not_decimals(self):
        for source, target in (
            ("In samples 1,2 were detected.", "在样本1、2中检测到。"),
            ("Figures 3,4 show the result.", "图3、4显示了结果。"),
        ):
            with self.subTest(source=source):
                self.assertEqual(numeric_values(source), numeric_values(target))
                self.assertEqual(check_translation(source, target)[0], [])

    def test_decimal_point_before_value_separator_does_not_merge_next_number(self):
        source = "pH 8.8, 10 mM KCl"
        target = "pH 8.8,10 mM KCl"
        self.assertEqual(numeric_values(source), numeric_values(target))
        self.assertEqual(numeric_unit_pairs(source), numeric_unit_pairs(target))
        self.assertEqual(check_translation(source, target)[0], [])

    def test_unit_parser_does_not_join_grouped_thousands_after_decimal(self):
        source = "pH 7.5, 250 mM HEPES"
        target = "pH 7.5,250 mM HEPES"
        self.assertEqual(numeric_values(source), numeric_values(target))
        self.assertEqual(numeric_unit_pairs(source), numeric_unit_pairs(target))
        self.assertEqual(numeric_unit_pairs(target)[("250", "mM")], 1)
        self.assertEqual(check_translation(source, target)[0], [])

    def test_scientific_notation_with_superscript_or_caret_exponent_matches(self):
        source = "1.2×10¹⁶ molecules"
        target = "1.2 × 10^16 分子"
        self.assertEqual(numeric_values(source), numeric_values(target))
        self.assertEqual(check_translation(source, target)[0], [])

    def test_compact_comma_in_number_enumeration_is_not_a_decimal(self):
        source = (
            "phenylalanine, tryptophan, naphthalene and 2, 3 and 4-chlorophenylalanine"
        )
        target = "苯丙氨酸、色氨酸、萘以及2,3和4-氯苯丙氨酸"
        self.assertEqual(numeric_values(source), numeric_values(target))
        self.assertEqual(check_translation(source, target)[0], [])

    def test_chinese_kilocalorie_unit_is_not_a_thousand_scale(self):
        source = "loss of 2.0 kcal mol\x02"
        target = "每摩尔减少2.0千卡的能量。"
        self.assertEqual(numeric_values(source), numeric_values(target))
        self.assertEqual(check_translation(source, target)[0], [])
        self.assertEqual(
            numeric_values(target), numeric_values("每摩尔减少2.0 千 卡的能量。")
        )

    def test_space_grouped_thousands_matches_comma_grouped_thousands(self):
        self.assertEqual(
            numeric_values("20 000 cells and 100 000 events"),
            numeric_values("20,000个细胞和100,000个事件"),
        )
        self.assertEqual(
            check_translation("About 20 000 cells.", "约20,000个细胞。")[0], []
        )

    def test_two_dimensional_rendering_preserves_the_dimension_count(self):
        self.assertEqual(check_translation("the 2D representation", "二维表示")[0], [])

    def test_scientific_notation_keeps_signed_exponent(self):
        self.assertEqual(numeric_values("Concentration 1.25e-3 mol/L."), {"1.25e-3": 1})
        self.assertEqual(
            check_translation("Concentration 1.25e-3 mol/L.", "浓度1.25e-3 mol/L。")[0],
            [],
        )

    def test_month_name_and_chinese_numeric_date_compare_as_one_date(self):
        source = "Accepted: 4 January 2023"
        self.assertEqual(numeric_values(source), numeric_values("已接受：2023年1月4日"))
        self.assertEqual(check_translation(source, "已接受：2023年1月4日")[0], [])
        self.assertTrue(check_translation(source, "已接受：2023年2月4日")[0])

    def test_month_year_date_matches_chinese_month_year(self):
        source = "Data extracted up until November 2025."
        self.assertEqual(
            numeric_values(source), numeric_values("数据提取截至2025年11月。")
        )
        self.assertEqual(check_translation(source, "数据提取截至2025年11月。")[0], [])
        self.assertTrue(check_translation(source, "数据提取截至2025年10月。")[0])

    def test_english_and_chinese_large_number_scales_compare_exactly(self):
        self.assertEqual(
            numeric_values("sales exceed $4 billion"),
            numeric_values("销售额超过40亿美元"),
        )
        self.assertEqual(
            check_translation("sales exceed $4 billion", "销售额超过40亿美元")[0], []
        )
        self.assertTrue(
            check_translation("sales exceed $4 billion", "销售额超过4亿美元")[0]
        )

    def test_explicit_chinese_quantities_can_preserve_source_numbers(self):
        self.assertEqual(
            chinese_quantity_values("患者完成一年治疗，分两批进行。"), {"1": 1, "2": 1}
        )
        self.assertEqual(check_translation("in 2 serial parts,", "分两批进行。")[0], [])
        self.assertEqual(
            check_translation("receiving 1 year of therapy", "接受一年治疗")[0], []
        )
        self.assertTrue(check_translation("in 2 serial parts,", "分三批进行。")[0])

    def test_chinese_ordinals_can_preserve_source_numbers(self):
        self.assertEqual(
            chinese_quantity_values("作为第二或第三线疗法。"), {"2": 1, "3": 1}
        )
        self.assertEqual(
            check_translation("as 2nd or 3rd line therapy", "作为第二或第三线疗法。")[
                0
            ],
            [],
        )

    def test_chinese_indefinite_article_is_not_counted_as_source_number(self):
        self.assertEqual(
            check_translation(
                "A recent study found a treatment.", "一项近期研究发现了一种治疗方法。"
            )[0],
            [],
        )


if __name__ == "__main__":
    unittest.main()
