import concurrent.futures
from threading import Event
import unittest
from string import Template
from pdf2zh.retain_quality import (
    check_translation,
    sentence_chunks,
    protect_terms,
    translate_checked,
    validate_cached_translation,
    prepare_translation_source,
)
from pdf2zh.retain_math import protect_block_math
from pdf2zh.retain_backend import metadata_reason
import fitz


class RetainQualityTests(unittest.TestCase):
    def test_negation_cannot_and_contractions(self):
        for auxiliary in (
            "cannot",
            "can't",
            "can’t",
            "doesn't",
            "doesn’t",
            "didn't",
            "isn't",
            "won't",
        ):
            with self.subTest(auxiliary=auxiliary):
                source = f"The assay {auxiliary} detect ALP."
                self.assertIn(
                    "negation_requires_review",
                    check_translation(source, "该测定能检测ALP。")[1],
                )
                self.assertNotIn(
                    "negation_requires_review",
                    check_translation(source, "该测定不能检测ALP。")[1],
                )

    def test_sentence_signal_cannot_move_to_an_unrelated_claim(self):
        cases = [
            (
                "The assay did not detect ALP. The control changed.",
                "该测定检测到ALP。对照没有变化。",
                "negation_requires_review",
            ),
            (
                "The assay may detect ALP. The control changed.",
                "该测定检测到ALP。对照可能有变化。",
                "uncertainty_requires_review",
            ),
            (
                "The assay works only if ALP is present. The control changed.",
                "ALP存在时测定有效。只有对照变化才有效。",
                "exclusive_condition_requires_review",
            ),
        ]
        for source, target, warning in cases:
            with self.subTest(warning=warning):
                self.assertIn(warning, check_translation(source, target)[1])

    def test_sentence_signal_allows_correct_and_merged_translation(self):
        source = "The assay did not detect ALP. The control changed."
        for target in (
            "该测定没有检测到ALP。对照发生变化。",
            "该测定没有检测到ALP，而对照发生变化。",
        ):
            self.assertEqual(check_translation(source, target), ([], []))
        self.assertEqual(
            check_translation(
                "The assay cannot detect ALP.",
                "Der Test kann ALP nicht nachweisen.",
                "de",
            ),
            ([], ["language_specific_semantic_checks_unavailable"]),
        )

    def test_cached_sentence_signal_is_refreshed_without_changing_target(self):
        from pdf2zh.retain_quality import refresh_translation_warnings

        source = "The assay may detect ALP. The control changed."
        target = "该测定检测到ALP。对照可能有变化。"
        original = {"warnings": [], "checked_chunks": []}
        refreshed = refresh_translation_warnings(source, target, original)
        self.assertIn("uncertainty_requires_review", refreshed["warnings"])
        self.assertEqual(original["warnings"], [])

    def test_additive_not_only_is_not_negative_but_still_requires_both_arms(self):
        source = (
            "The sensor not only had good sensitivity but also reliable selectivity."
        )
        self.assertEqual(
            check_translation(source, "该传感器不仅灵敏度高，还具有可靠的选择性。"),
            ([], []),
        )
        self.assertIn(
            "additive_relation_requires_review",
            check_translation(source, "该传感器灵敏度高。")[1],
        )
        self.assertNotIn(
            "negation_requires_review",
            check_translation(source, "该传感器灵敏度高。")[1],
        )

    def test_not_only_does_not_mask_a_real_negation(self):
        source = "The treatment not only failed but did not improve survival."
        warnings = check_translation(source, "这种治疗不仅失败，而且改善了生存率。")[1]
        self.assertIn("negation_requires_review", warnings)

    def test_prevention_reversal_is_reviewed_without_paper_specific_protection(self):
        source = "To prevent false positives, evaluate selectivity."
        self.assertIn(
            "prevention_requires_review",
            check_translation(source, "为确保出现假阳性，应评估选择性。")[1],
        )
        self.assertEqual(
            check_translation(source, "为防止假阳性，应评估选择性。"), ([], [])
        )
        self.assertEqual(
            check_translation("The assay avoids contamination.", "该测定避免污染。"),
            ([], []),
        )

    def test_unrelated_prevention_sentence_cannot_hide_a_missing_one(self):
        source = "Prevent contamination. Avoid false positives."
        target = "防止污染。确保出现假阳性。"
        self.assertIn(
            "prevention_requires_review", check_translation(source, target)[1]
        )

    def test_negated_prevention_keeps_negation_review(self):
        self.assertEqual(
            check_translation(
                "The assay does not prevent contamination.", "该测定不能防止污染。"
            ),
            ([], []),
        )
        self.assertIn(
            "negation_requires_review",
            check_translation(
                "The assay does not prevent contamination.", "该测定防止污染。"
            )[1],
        )
        self.assertIn(
            "prevention_requires_review",
            check_translation(
                "The assay not only prevents contamination but also improves accuracy.",
                "该测定不仅导致污染，而且改善准确性。",
            )[1],
        )

    def test_only_when_requires_condition_scope(self):
        source = "Absorbance at 450 nm changed only when ALP was present."
        wrong = "当ALP存在时，吸光度仅在450 nm处发生变化。"
        right = "只有ALP存在时，450 nm处的吸光度才发生变化。"
        self.assertIn(
            "exclusive_condition_requires_review", check_translation(source, wrong)[1]
        )
        self.assertEqual(check_translation(source, right), ([], []))
        self.assertEqual(
            check_translation(
                "The assay works only if ALP is present.", "仅当ALP存在时，测定才有效。"
            ),
            ([], []),
        )

    def test_cached_semantic_warnings_refresh_both_additions_and_removals(self):
        from pdf2zh.retain_quality import refresh_translation_warnings, digest

        cases = [
            (
                "To prevent false positives.",
                "为确保出现假阳性。",
                [],
                ["prevention_requires_review"],
            ),
            (
                "The sensor not only worked but also improved accuracy.",
                "该传感器不仅有效，还提升准确性。",
                ["negation_requires_review"],
                [],
            ),
        ]
        for source, target, old, expected in cases:
            quality = {
                "warnings": old,
                "checked_chunks": [
                    {
                        "source": source,
                        "target": target,
                        "warnings": old,
                        "errors": [],
                        "integrity": digest([source, target]),
                    }
                ],
            }
            refreshed = refresh_translation_warnings(source, target, quality)
            self.assertEqual(refreshed["warnings"], expected)
            self.assertEqual(refreshed["checked_chunks"][0]["warnings"], expected)
            self.assertEqual(quality["warnings"], old)

    def test_non_chinese_semantic_blind_spots_are_explicit(self):
        for source in (
            "Prevent contamination.",
            "The assay works only when ALP is present.",
            "It not only worked but also improved accuracy.",
        ):
            self.assertEqual(
                check_translation(source, source, "de"),
                ([], ["language_specific_semantic_checks_unavailable"]),
            )

    def test_tentative_evidence_is_not_replaced_by_ability_or_unrelated_uncertainty(
        self,
    ):
        source = "The structures may benefit from donor groups."
        self.assertIn(
            "uncertainty_requires_review",
            check_translation(source, "这些结构可以受益于供体基团。")[1],
        )
        self.assertEqual(
            check_translation(source, "这些结构可能受益于供体基团。"), ([], [])
        )
        source = "This may improve activity. The sample might change."
        self.assertIn(
            "uncertainty_requires_review",
            check_translation(source, "这可以提高活性。样品可能发生变化。")[1],
        )
        self.assertEqual(
            check_translation("The sensor could detect ALP.", "传感器可以检测ALP。"),
            ([], []),
        )

    def test_passive_may_be_used_keeps_tentative_signal_with_ke_yong_yu(self):
        source = "These residues may then later be used to further improve the peptide."
        for target in (
            "这些残基随后可用于进一步优化该肽。",
            "这些残基随后可以用于进一步优化该肽。",
        ):
            with self.subTest(target=target):
                self.assertNotIn(
                    "uncertainty_requires_review", check_translation(source, target)[1]
                )
        source = "It may be possible to introduce mutations."
        self.assertNotIn(
            "uncertainty_requires_review",
            check_translation(source, "可以考虑引入突变。")[1],
        )

    def test_spaced_non_ddr_and_prevented_are_recognized_in_chinese(self):
        source = "The study targets non-DDR pathways."
        self.assertNotIn(
            "negation_requires_review",
            check_translation(source, "该研究针对非 DDR 通路。")[1],
        )
        source = "Unexpected toxicity prevented further dose escalation."
        self.assertNotIn(
            "prevention_requires_review",
            check_translation(source, "意外毒性阻碍了进一步增加剂量。")[1],
        )
        self.assertNotIn(
            "negation_requires_review",
            check_translation(
                "Nonetheless, the treatment was effective.",
                "尽管如此，该治疗仍然有效。",
            )[1],
        )

    def test_standalone_reference_url_may_remain_unchanged(self):
        from pdf2zh.retain_quality import _check_chunk

        self.assertEqual(
            _check_chunk("example.org/journal", "example.org/journal", "zh")[0], []
        )
        self.assertEqual(
            _check_chunk(
                "https://doi.org/10.1234/example",
                "https://doi.org/10.1234/example",
                "zh",
            )[0],
            [],
        )
        self.assertIn(
            "no_target_language_text",
            _check_chunk(
                "We demonstrate robust mechanism and proof.",
                "We demonstrate robust mechanism and proof.",
                "zh",
            )[0],
        )

    def test_standalone_doi_and_reference_url_are_preserved_by_parser(self):
        page = fitz.Rect(0, 0, 600, 800)
        self.assertEqual(
            metadata_reason(
                "DOI: 10.1234/synthetic-geometry.2026", [40, 280, 180, 300], page
            ),
            "publisher_identifier",
        )
        self.assertEqual(
            metadata_reason("example.org/journal", [40, 310, 180, 330], page),
            "publisher_identifier",
        )

    def test_author_credit_with_initial_and_name_particle_is_preserved(self):
        self.assertEqual(
            metadata_reason(
                "Avery P. van Brook", [58, 663, 141, 672], fitz.Rect(0, 0, 600, 800)
            ),
            "author_names",
        )

    def test_access_kicker_is_preserved_as_publisher_header(self):
        self.assertEqual(
            metadata_reason("ACCESS", [51, 211, 100, 226], fitz.Rect(0, 0, 607, 801)),
            "publisher_header",
        )

    def test_top_cite_this_strip_is_preserved_as_publisher_metadata(self):
        text = "Cite This: J. Example 2026, 12, 250-258 Read Online"
        self.assertEqual(
            metadata_reason(text, [75, 179, 500, 196], fitz.Rect(0, 0, 607, 801)),
            "publisher_citation",
        )

    def test_hyphenated_author_list_is_preserved(self):
        self.assertEqual(
            metadata_reason(
                "Jiachen Lin1,9, Ruiming Xu 2,6,7 , Xin-Yu An 8 & Wei Luo 2,6,7",
                [300, 120, 560, 190],
                fitz.Rect(0, 0, 600, 800),
            ),
            "author_names",
        )

    def test_instrument_and_reference_prose_is_not_an_author_list(self):
        text = "Instrumentation images were obtained using a FEI Tecnai 2 and Bruker Daltonics 4 instrument. The sample was analyzed."
        self.assertEqual(
            metadata_reason(text, [40, 50, 295, 304], fitz.Rect(0, 0, 600, 800)), ""
        )
        text = "U/mg, the SOD activity reported by John Smith 1 and Mary Jones 2 was higher than that of other samples."
        self.assertEqual(
            metadata_reason(text, [306, 338, 562, 743], fitz.Rect(0, 0, 600, 800)), ""
        )

    def test_quantities_cannot_split_or_drop_micro_prefix(self):
        from pdf2zh.retain_quality import restore_protection

        source = "Cells treated with 200 μM for 24 hours, at -5 °C. IC {v100} > 100 μM."
        prepared, mapping, original, _ = prepare_translation_source(source)
        for value in ("200 μM", "24 hours", "-5 °C", "> 100 μM"):
            self.assertIn(value, mapping.values())
        self.assertEqual(restore_protection(prepared, mapping), source)
        self.assertTrue(
            check_translation(
                source, "细胞在-5°C下以200 M处理24小时。IC {v100} > 100 μM。"
            )[0]
        )

    def test_superscripted_unit_keeps_its_value_in_one_identity(self):
        from pdf2zh.retain_quality import restore_protection

        source = "The peak around 1730 cm− {v50000103} increased."
        prepared, mapping, original, _ = prepare_translation_source(source)
        self.assertIn("1730 cm− {v50000103}", mapping.values())
        self.assertNotIn("1730", prepared)
        self.assertEqual(restore_protection(prepared, mapping), source)
        self.assertTrue(
            check_translation(source, "峰在1730左右，cm− {v50000103}增强。")[0]
        )

    def test_citation_spacing_does_not_change_numbers(self):
        self.assertEqual(
            check_translation(
                "Cells [1, 2] survived at 0.05 mg/kg.", "细胞[1,2]在0.05 mg/kg下存活。"
            )[0],
            [],
        )

    def test_written_number_to_digit_is_allowed(self):
        self.assertEqual(
            check_translation("Training on eight GPUs.", "在8个GPU上训练。")[0], []
        )

    def test_incidental_very_does_not_hide_lost_negation(self):
        self.assertIn(
            "negation_requires_review",
            check_translation(
                "Attention without scaling is worse.", "缩放后的注意力非常差。"
            )[1],
        )

    def test_negation_in_another_sentence_does_not_hide_reversed_condition(self):
        source = (
            "If the PPI site is not known, peptides can be generated. "
            "The membrane removes any unbound protein."
        )
        reversed_target = "如果已知PPI位点，可以生成肽段。膜会去除未结合的蛋白质。"
        correct_target = "如果PPI位点未知，可以生成肽段。膜会去除未结合的蛋白质。"
        self.assertIn(
            "negation_requires_review", check_translation(source, reversed_target)[1]
        )
        self.assertNotIn(
            "negation_requires_review", check_translation(source, correct_target)[1]
        )

    def test_model_label_period_still_ends_a_sentence(self):
        from pdf2zh.retain_quality import _sentences_for_negation_review

        text = "We evaluate Model A. The performance is better."
        self.assertEqual(
            _sentences_for_negation_review(text),
            [
                "We evaluate Model A.",
                "The performance is better.",
            ],
        )
        chunks = sentence_chunks(
            "We evaluate Model A. The performance is better and the model remains stable across the full test cohort.",
            limit=35,
        )
        self.assertEqual(chunks[0], "We evaluate Model A.")

    def test_number_abbreviation_does_not_trigger_negation_but_no_does(self):
        for source, target in [
            ("The reaction was performed in tube no. 1.", "反应在1号试管中进行。"),
            ("Sample No. 2 was heated.", "2号样品被加热。"),
        ]:
            self.assertNotIn(
                "negation_requires_review", check_translation(source, target)[1]
            )
        self.assertIn(
            "negation_requires_review",
            check_translation("No cells survived.", "细胞存活。")[1],
        )

    def test_sentence_boundaries_preserve_name_particles_and_spaced_abbreviations(self):
        from pdf2zh.retain_quality import _sentences_for_negation_review

        for phrase in (
            "P. van Wier",
            "E. von Hippel",
            "M. de Jong",
            "A. B. van Wier",
            "e. g. the sample",
            "i. e. the control",
        ):
            text = "We cite " + phrase + " in our study. The result was reproduced."
            self.assertEqual(
                _sentences_for_negation_review(text),
                ["We cite " + phrase + " in our study.", "The result was reproduced."],
            )

    def test_model_label_boundary_does_not_hide_a_lost_negation(self):
        source = "We do not choose Model A. We do not choose Model B."
        target = "我们选择模型A。我们不选择模型B。"
        self.assertIn("negation_requires_review", check_translation(source, target)[1])

    def test_incubation_time_and_temperature_relationship_is_reviewed(self):
        source = "The samples were incubated for 6 h at 37 °C."
        scrambled = "样品在6 h温度下孵育37 °C小时。"
        correct = "样品在37 °C下孵育6小时。"
        self.assertIn(
            "incubation_conditions_requires_review",
            check_translation(source, scrambled)[1],
        )
        self.assertNotIn(
            "incubation_conditions_requires_review",
            check_translation(source, correct)[1],
        )

    def test_non_chinese_targets_do_not_receive_chinese_semantic_false_positives(self):
        source = (
            "Cells do not survive. Samples were incubated for 6 h at 37 °C. "
            "The result may change."
        )
        target = (
            "Les cellules ne survivent pas. Les échantillons ont été incubés "
            "à 37 °C pendant 6 h. Le résultat peut changer."
        )
        warnings = check_translation(source, target, lang_out="fr")[1]
        self.assertEqual(warnings, ["language_specific_semantic_checks_unavailable"])

    def test_incubation_conditions_protect_quantities_without_replacing_sentence_grammar(
        self,
    ):
        source = "The samples were incubated for 6 h at 37 °C."
        prepared, terms, source_mapping, _ = prepare_translation_source(source)
        self.assertIn("incubated", prepared)
        self.assertNotIn("were", str(terms.values()))
        self.assertIn("6 h", source_mapping.values())
        self.assertIn("37 °C", source_mapping.values())
        self.assertNotIn("在37 °C下孵育6 h", terms.values())
        self.assertNotIn("孵育", str(terms.values()))

    def test_incubation_protection_does_not_inject_chinese_for_other_targets(self):
        prepared, terms, _, _ = prepare_translation_source(
            "The sample was incubated for 6 h at 37 °C.", lang_out="fr"
        )
        self.assertIn("incubated", prepared)
        self.assertNotIn("在37 °C下孵育6 h", terms.values())

    def test_optical_tweezers_tether_terms_are_curated(self):
        source = (
            "A molecular tether was formed and single-tether formation was confirmed. "
            "The tethered molecule was kept in the same channel with the sample construct. "
            "An SV bead was pre-incubated with the sample construct."
        )
        prepared, terms, _, _ = prepare_translation_source(source)
        self.assertIn("分子系链", terms.values())
        self.assertIn("单条系链的形成", terms.values())
        self.assertIn("系链连接的分子", terms.values())
        self.assertIn("样本构建体", terms.values())
        self.assertIn("预先与样本构建体孵育", terms.values())
        self.assertNotIn("molecular tether", prepared)

    def test_random_review_method_terms_use_attested_chinese_names(self):
        source = (
            "Run-off transcription uses Mg-pyrophosphate and novobiocin. Optical traps have trap distance "
            "and trap stiffnesses. "
            "The list also includes spermidine."
        )
        _, terms, _, _ = prepare_translation_source(source)
        self.assertIn("体外径流转录", terms.values())
        self.assertIn("新生霉素", terms.values())
        self.assertIn("焦磷酸镁", terms.values())
        self.assertIn("光阱间距", terms.values())
        self.assertIn("光阱刚度", terms.values())
        self.assertIn("亚精胺", terms.values())

    def test_restoring_protected_chinese_terms_removes_only_cjk_boundary_spaces(self):
        from pdf2zh.retain_quality import restore_protection

        self.assertEqual(
            restore_protection("形成了 {v1} 后续", {"{v1}": "分子系链"}),
            "形成了分子系链后续",
        )
        self.assertEqual(
            restore_protection("形成了 {v1} with 20 mM", {"{v1}": "分子系链"}),
            "形成了分子系链 with 20 mM",
        )

    def test_non_prefix_negation_is_reviewed_when_translation_reverses_it(self):
        source = "non-radioactive labelled RNA molecules were used"
        self.assertIn(
            "negation_requires_review",
            check_translation(source, "使用了放射性标记RNA分子")[1],
        )
        self.assertNotIn(
            "negation_requires_review",
            check_translation(source, "使用了非放射性标记RNA分子")[1],
        )

    def test_author_names_with_separate_superscript_spans_are_preserved(self):
        self.assertEqual(
            metadata_reason(
                "Wei Qiu 1,2# , Qing Lin 1# , Ming Tian 3",
                [20, 70, 500, 90],
                fitz.Rect(0, 0, 600, 800),
            ),
            "author_names",
        )
        self.assertEqual(
            metadata_reason(
                "Qian Lu 1* and Chen Jian 1*",
                [20, 90, 500, 120],
                fitz.Rect(0, 0, 600, 800),
            ),
            "author_names",
        )

    def test_author_list_with_initials_and_affiliations_is_preserved(self):
        text = (
            "J. Bright 1, A. Welch 2, M. Müller 1, T. King 1, A. G. Larsen 3, "
            "O. Noland 1, K. Baxter 4, V. Wright 1, L. Larkin 2, L. Bell 1, "
            "R. W. Phillips 1, J. Holt 3, J. Avery 4, M. Moore 2 & B. Crane 1,5"
        )
        self.assertEqual(
            metadata_reason(text, [30, 110, 570, 150], fitz.Rect(0, 0, 600, 800)),
            "author_names",
        )

    def test_missing_numeric_value_is_rejected(self):
        self.assertTrue(check_translation("Dose 20 and 30 mg/kg.", "剂量20 mg/kg。")[0])

    def test_extra_numeric_value_is_rejected(self):
        self.assertTrue(check_translation("Dose 20 mg/kg.", "剂量20和30 mg/kg。")[0])

    def test_number_formatting_is_allowed(self):
        self.assertEqual(check_translation("1,000 cells.", "1000个细胞。")[0], [])

    def test_percentage_and_temperature_cannot_lose_units(self):
        self.assertTrue(check_translation("5% at 37°C.", "5在37下。")[0])
        self.assertEqual(check_translation("5% at 37°C.", "百分之5,37摄氏度。")[0], [])

    def test_units_cannot_disappear(self):
        self.assertIn(
            "missing_units:mg/kg", check_translation("Dose 20 mg/kg.", "剂量20。")[0]
        )

    def test_translated_units_are_allowed(self):
        self.assertEqual(
            check_translation("Dose 20 mg/kg.", "剂量20毫克/千克。")[0], []
        )
        for source, target in (
            ("Dose 20 mg/kg.", "剂量20毫克每千克。"),
            ("Dose 20 mg/kg.", "剂量20毫克/公斤。"),
            ("Concentration 20 mg/mL.", "浓度20毫克每毫升。"),
        ):
            with self.subTest(target=target):
                self.assertEqual(check_translation(source, target)[0], [])

    def test_missing_formula_token_is_rejected(self):
        self.assertIn(
            "protected_token_mismatch", check_translation("Factor {v100}.", "因子。")[0]
        )

    def test_duplicate_formula_is_rejected(self):
        self.assertTrue(check_translation("Factor {v100}.", "因子{v100}{v100}。")[0])

    def test_warning_does_not_claim_semantic_validation(self):
        self.assertIn(
            "negation_requires_review",
            check_translation("Cells do not survive.", "细胞存活。")[1],
        )

    def test_whole_long_text_and_token_survive_chunking(self):
        text = ("A long paragraph remains complete. " * 75) + "{v100000} tail."
        pieces = sentence_chunks(text)
        self.assertEqual(" ".join(pieces), text)
        self.assertTrue(all(len(p) <= 300 for p in pieces))

    def test_long_scientific_sentence_keeps_negation_and_repair_clause_together(self):
        sentence = (
            "After several simulated load cycles the controller records a series of small calibration errors "
            "that cannot be effectively corrected by the original control circuit when its clock is disabled, "
            "and the test writer deliberately keeps the explanation in one complete sentence to preserve "
            "the causal relationship required for interpretation by the reader."
        )
        text = sentence + " The next sentence reports the measured response."
        pieces = sentence_chunks(text, limit=120)
        self.assertEqual(
            pieces, [sentence, "The next sentence reports the measured response."]
        )
        self.assertIn("cannot be effectively corrected", pieces[0])

    def test_sentence_chunking_does_not_break_common_paper_abbreviations(self):
        text = "The assay is shown in Fig. 2a and Eq. 3. Dr. Lee reports e.g. stable values, i.e. no change; see Figs. 4 and 5."
        pieces = sentence_chunks(text, limit=35)
        self.assertEqual(" ".join(pieces), text)
        for abbreviation in ("Fig.", "Eq.", "Dr.", "e.g.", "i.e.", "Figs."):
            self.assertFalse(
                any(piece.endswith(abbreviation) for piece in pieces[:-1]),
                (abbreviation, pieces),
            )

    def test_sentence_chunking_distinguishes_repeated_peptide_number_from_decimal(self):
        first = "The conjugation produced peptide 61."
        second = "61 showed increased activity."
        self.assertEqual(
            sentence_chunks(f"{first} {second}", limit=30), [first, second]
        )
        first = "The measured value of 61. 61 was higher."
        self.assertEqual(
            sentence_chunks(f"{first} The assay was repeated.", limit=30),
            [first, "The assay was repeated."],
        )

    def test_sentence_chunking_keeps_adjacent_citation_with_preceding_sentence(self):
        first = "The pathway may be a future target for cancer therapy.{v3}{v4}"
        second = "However, another pathway is also active."
        for limit in (48, len(first) - 1):
            with self.subTest(limit=limit):
                self.assertEqual(
                    sentence_chunks(first + second, limit=limit, hard_limit=75),
                    [first, second],
                )

    def test_sentence_chunking_keeps_author_initial_with_surname(self):
        text = (
            "The experiment follows J. Smith et al. The next section describes results."
        )
        pieces = sentence_chunks(text, limit=35)
        self.assertEqual(" ".join(pieces), text)
        self.assertFalse(any(piece.endswith("J.") for piece in pieces[:-1]), pieces)
        from pdf2zh.retain_quality import _sentences_for_negation_review

        self.assertEqual(
            _sentences_for_negation_review(
                "A. B. Johnson reported the result. Next we test it."
            ),
            ["A. B. Johnson reported the result.", "Next we test it."],
        )

    def test_unknown_author_name_is_not_invented(self):
        self.assertEqual(
            metadata_reason(
                "Yunxin Wu1, Xinya Gao2, Jiaxin Lin3",
                [20, 70, 500, 90],
                fitz.Rect(0, 0, 600, 800),
            ),
            "author_names",
        )

    def test_curated_terms_preserve_existing_formula_tokens(self):
        protected, mapping = protect_terms(
            "dl-3-n-butylphthalide and {v1} edaravone dexborneol.", "zh"
        )
        self.assertIn("{v1}", protected)
        self.assertNotIn("{v1}", mapping)
        self.assertIn("依达拉奉右莰醇", mapping.values())

    def test_raw_output_is_not_written_to_legacy_cache(self):
        class Translator:
            def translate(self, text):
                raise AssertionError("Legacy cache write must not run")

            def do_translate(self, text):
                return "错误的译文。"

        with self.assertRaisesRegex(ValueError, "校验失败"):
            translate_checked("Dose count 20.", Translator())

    def test_bad_translation_never_passes(self):
        class Bad:
            def translate(self, text):
                return "删除全部内容。"

        with self.assertRaisesRegex(ValueError, "校验失败"):
            translate_checked("Factor {v100}, count 20.", Bad())

    def test_cancellation_before_any_request(self):
        event = Event()
        event.set()

        class Never:
            def translate(self, text):
                raise AssertionError("Must not call model")

        with self.assertRaises(concurrent.futures.CancelledError):
            translate_checked("Test.", Never(), cancel=event)

    def test_cmr_body_font_is_not_all_math(self):
        line = {
            "spans": [
                {
                    "text": "The cells survived.",
                    "font": "CMR10",
                    "size": 10,
                    "bbox": [0, 0, 100, 10],
                }
            ]
        }
        lines, math = protect_block_math({"lines": [line]}, 0)
        self.assertEqual(lines, ["The cells survived."])
        self.assertEqual(math, [])

    def test_formula_clusters_fraction_and_native_subscript(self):
        spans = [
            {"text": "scale by ", "font": "Times", "size": 10, "bbox": [0, 0, 40, 10]},
            {"text": "1", "font": "CMR7", "size": 7, "bbox": [41, 0, 45, 7]},
            {"text": "√d", "font": "CMMI10", "size": 10, "bbox": [41, 8, 52, 18]},
            {"text": "k", "font": "CMMI7", "size": 7, "bbox": [52, 12, 55, 19]},
        ]
        lines, math = protect_block_math({"lines": [{"spans": spans}]}, 0, 3)
        self.assertEqual(len(math), 1)
        self.assertIn("{v3100}", lines[0])
        self.assertGreater(math[0]["height_em"], 1)

    def test_swapped_numbers_between_units_are_rejected(self):
        self.assertTrue(
            any(
                "changed_number_unit_pairs" in e
                for e in check_translation(
                    "Dose 20 mg/kg at 5 μM.", "剂量5 mg/kg，浓度20 μM。"
                )[0]
            )
        )

    def test_negative_value_cannot_change_sign(self):
        self.assertTrue(check_translation("Stored at −5°C.", "储存在5°C。")[0])
        self.assertEqual(
            check_translation("Stored at −5°C.", "储存在-5摄氏度。")[0], []
        )

    def test_scientific_small_units_remain_associated_with_numbers(self):
        self.assertTrue(
            check_translation("Added 5 μg/mL and 20 mV.", "加入5 mg/mL，电势20 mV。")[0]
        )
        self.assertEqual(
            check_translation(
                "Added 5 μg/mL and 20 mV.", "加入5微克/毫升，电势20毫伏。"
            )[0],
            [],
        )

    def test_cdot_sample_names_are_protected_as_whole_labels(self):
        text = "C-dots-PS-HCl was less active than C-dots-HCl; C-dots-NaBH {v50001103} was reduced."
        translated, quality = translate_checked(
            text,
            type(
                "T",
                (),
                {
                    "do_translate": lambda self, chunk: chunk.replace(
                        "was less active than", "活性低于"
                    ).replace("was reduced", "被还原"),
                },
            )(),
        )
        self.assertIn("C-dots-PS-HCl", translated)
        self.assertIn("C-dots-HCl", translated)
        self.assertIn("C-dots-NaBH {v50001103}", translated)
        self.assertEqual(quality["protected_literals"], 3)

    def test_science_unit_and_sample_temperature_stay_with_source_marker(self):
        source = (
            "cm− {v30000100}; NaBH {v50001101}; C-dots-NaOH-HI-200 °C; {v12}-200 °C"
        )
        prepared, terms, source_mapping, _ = prepare_translation_source(source)
        self.assertNotIn("cm− {v30000100}", prepared)
        self.assertNotIn("NaBH {v50001101}", prepared)
        self.assertEqual(len(terms), 4)
        self.assertIn("cm− {v30000100}", terms.values())
        self.assertIn("NaBH {v50001101}", terms.values())
        self.assertIn("C-dots-NaOH-HI-200 °C", terms.values())
        self.assertIn("{v12}-200 °C", terms.values())
        translated, quality = translate_checked(
            source,
            type(
                "T",
                (),
                {
                    "do_translate": lambda self, chunk: chunk,
                },
            )(),
        )
        self.assertEqual(translated, source)
        self.assertTrue(validate_cached_translation(source, translated, quality))

    def test_invalid_long_chunk_retries_in_shorter_fragments_without_prompt_leak(self):
        class Translator:
            prompt_template = Template("Translate to $lang_out.\n$text")
            original_prompt = prompt_template.template

            def __init__(self):
                self.calls = []

            def do_translate(self, text):
                self.calls.append((text, self.prompt_template.template))
                if len(text) > 250:
                    return (
                        "Preserve EVERY {vN} placeholder and numerical value exactly."
                    )
                return text.replace("Cells", "细胞")

        translator = Translator()
        source = " ".join(["Cells at 20 mg/kg {v100} remained stable."] * 14)
        translated, quality = translate_checked(source, translator)
        self.assertNotIn("Preserve EVERY", translated)
        self.assertEqual(check_translation(source, translated)[0], [])
        self.assertTrue(any(len(text) <= 250 for text, _ in translator.calls))
        self.assertTrue(
            all(prompt == translator.original_prompt for _, prompt in translator.calls)
        )
        self.assertGreater(quality["retries"], 0)

    def test_cached_paragraph_requires_current_protection_and_complete_proofs(self):
        class Translator:
            do_translate = lambda self, text: text.replace("Cells", "细胞").replace(
                "less active than", "活性低于"
            )

        source = (
            "C-dots-PS-HCl was less active than C-dots-HCl. Cells survived at 20 mg/kg."
        )
        target, quality = translate_checked(source, Translator())
        self.assertTrue(validate_cached_translation(source, target, quality))
        self.assertFalse(
            validate_cached_translation(source, target + " extra", quality)
        )
        legacy = dict(quality)
        legacy.pop("proof_revision", None)
        legacy.pop("prepared_source_digest", None)
        self.assertTrue(validate_cached_translation(source, target, legacy))
        changed = dict(quality)
        changed["checked_chunks"] = quality["checked_chunks"][:-1]
        self.assertFalse(validate_cached_translation(source, target, changed))

    def test_cached_semantic_warnings_are_refreshed_without_model_calls(self):
        import tempfile, json
        from pathlib import Path
        from pdf2zh.retain_quality import refresh_translation_warnings, atomic_json

        class Translator:
            def __init__(self, folder):
                self.chunk_checkpoint = folder
                self.calls = 0

            def do_translate(self, text):
                self.calls += 1
                return "细胞可以存活。"

        source = "Cells do not survive."
        with tempfile.TemporaryDirectory() as folder:
            translator = Translator(folder)
            target, quality = translate_checked(source, translator)
            quality["warnings"] = []
            for proof in quality["checked_chunks"]:
                proof["warnings"] = []
            self.assertTrue(validate_cached_translation(source, target, quality))
            refreshed = refresh_translation_warnings(source, target, quality)
            self.assertIn("negation_requires_review", refreshed["warnings"])
            self.assertEqual(
                quality["warnings"], [], "refresh must not mutate persisted data"
            )
            for path in Path(folder).glob("*.json"):
                record = json.loads(path.read_text())
                record["warnings"] = ["incubation_conditions_requires_review"]
                atomic_json(path, record)
            _, cached = translate_checked(source, translator)
            self.assertEqual(translator.calls, 1)
            self.assertEqual(cached["warnings"], ["negation_requires_review"])
            self.assertEqual(
                cached["checked_chunks"][0]["warnings"], ["negation_requires_review"]
            )

    def test_lost_anchor_uses_ordered_source_intervals_and_marks_review(self):
        class Translator:
            def __init__(self):
                self.calls = []

            def do_translate(self, text):
                self.calls.append(text)
                if "{v2}" in text or "{v3}" in text:
                    return "SOD纳米酶的使用具有挑战性"
                if text.startswith("SOD nanozymes"):
                    return "SOD纳米酶的使用"
                if text.startswith("and particles"):
                    return "以及颗粒"
                if text.startswith("are challenging"):
                    return "具有挑战性"
                return "错误译文"

        translator = Translator()
        source = "SOD nanozymes used {v2} and particles {v3} are challenging."
        target, quality = translate_checked(source, translator)
        self.assertLess(target.index("{v2}"), target.index("{v3}"))
        self.assertIn("protected_anchor_fallback_requires_review", quality["warnings"])
        self.assertEqual(
            sum("{v2}" in call or "{v3}" in call for call in translator.calls), 2
        )
        fallback_calls = translator.calls[2:]
        self.assertEqual(len(fallback_calls), 3)
        self.assertFalse(
            any("{v2}" in call or "{v3}" in call for call in fallback_calls)
        )
        self.assertTrue(validate_cached_translation(source, target, quality))
        broken = dict(quality)
        broken["checked_chunks"] = [dict(quality["checked_chunks"][0])]
        broken["checked_chunks"][0]["anchor_fallback"] = dict(
            broken["checked_chunks"][0]["anchor_fallback"]
        )
        broken["checked_chunks"][0]["anchor_fallback"]["anchors"] = []
        self.assertFalse(validate_cached_translation(source, target, broken))


class ProtectedIdentityRestorationTests(unittest.TestCase):
    def test_nested_identity_restores_only_local_tokens(self):
        from pdf2zh.retain_quality import restore_protection

        result = restore_protection(
            "{v2}", {"{v1}": "NaBH", "{v2}": "{v1} {v50001101}"}
        )
        self.assertEqual(result, "NaBH {v50001101}")
        with self.assertRaises(ValueError):
            restore_protection("{v1}", {"{v1}": "{v2}", "{v2}": "{v1}"})

    def test_prose_before_curated_term_is_never_a_formula_identity(self):
        from pdf2zh.retain_quality import prepare_translation_source

        prepared, mapping, _, _ = prepare_translation_source(
            "For hydrothermal synthesis, the material was studied in vivo."
        )
        self.assertTrue(prepared.startswith("For "))
        self.assertFalse(any(v.startswith("For ") for v in mapping.values()))

    def test_capitalized_english_words_before_formula_markers_remain_translatable(self):
        from pdf2zh.retain_quality import prepare_translation_source

        for word in ("In", "If", "An", "No", "As"):
            with self.subTest(word=word):
                prepared, mapping, source_mapping, _ = prepare_translation_source(
                    f"{word} {{v100}}, the result changed."
                )
                self.assertTrue(prepared.startswith(f"{word} "), prepared)
                self.assertFalse(
                    any(
                        value.startswith(f"{word} {{v100}}")
                        for value in mapping.values()
                    )
                )
                self.assertNotIn(word, mapping.values())

    def test_source_term_dedup_keeps_short_term_when_it_occurs_separately(self):
        from pdf2zh.hy_mt2 import source_terms

        sentence = (
            "The sample construct and the pre-incubated with the sample construct label "
            "are listed separately on the diagram."
        )
        sources = {entry["source"] for entry in source_terms(sentence, "zh")}
        self.assertIn("pre-incubated with the sample construct", sources)
        self.assertIn("sample construct", sources)

    def test_source_terms_normalize_unicode_compatibility_ligatures(self):
        import unicodedata
        from unittest.mock import patch
        from pdf2zh.hy_mt2 import ACADEMIC_TERMS, source_terms

        original = "optical ﬁlter"
        normalized = unicodedata.normalize("NFKC", original)
        with patch.dict(ACADEMIC_TERMS, {original: "光学滤光片"}):
            found = {term["source"] for term in source_terms(normalized, "zh")}
        self.assertIn(normalized, found)

    def test_curated_term_protection_matches_ligatures_without_rewriting_formula(self):
        import unicodedata
        from unittest.mock import patch
        from pdf2zh.retain_quality import TRUSTED_TERMS

        original = "optical ﬁlter"
        normalized = unicodedata.normalize("NFKC", original)
        with patch.dict(TRUSTED_TERMS, {original: "光学滤光片"}):
            for source in (original, normalized):
                evidence = {}
                protected, mapping = protect_terms(
                    source + "; x² {v900}.", "zh", source_mapping=evidence
                )
                self.assertIn("光学滤光片", mapping.values())
                self.assertIn(source, evidence.values())
                self.assertTrue(protected.endswith("; x² {v900}."))
