"""Milestone 1 Test Suite: Captions, Footnotes & Adaptive Leading Regression.

Covers:
1. Table and figure caption detection, regex delimiter guards, and continuation tethering (role='caption').
2. Caption line-height clamping (fit_min_leading_em >= 0.35em) and optical font floors.
3. bounded_repair adaptive leading micro-adjustment near obstacles and page bottom boundaries.
4. Ledger 100% preservation, zero critical defects gate, and fallback invariants.
"""

from copy import deepcopy
import unittest
import fitz

from pdf2zh.retain_audit import (
    build_ledger,
    document_quality,
    page_quality,
    bounded_repair,
    area,
)
from pdf2zh.retain_backend import (
    classify_caption_continuations,
    _CAPTION_PREFIX_RE,
)
from pdf2zh.retain_worker import (
    local_block_typography,
    CAPTION_MIN_LEADING_EM,
)


class TestTableCaptionsAndContinuations(unittest.TestCase):
    """Test Suite 1: Table caption detection, tethering, and node tagging."""

    def test_01_table_caption_and_horizontal_continuation(self):
        """Figure 1: caption and its horizontally adjacent continuation line are both tagged as caption."""
        items = [
            {
                "item_id": "p1-b0-g0",
                "page_idx": 0,
                "source_text": "Figure 1: Synthetic lethality interactions in cancer models.",
                "bbox": [40.0, 50.0, 280.0, 120.0],
                "layout_role": "paragraph",
                "source_nodes": [
                    {
                        "node_id": "p1-b0-l0",
                        "role": "paragraph",
                        "original": "Figure 1: Synthetic lethality interactions in cancer models.",
                    }
                ],
            },
            {
                "item_id": "p1-b1-g0",
                "page_idx": 0,
                "source_text": "Data collected across three independent cancer cell lines.",
                "bbox": [290.0, 50.0, 550.0, 120.0],
                "layout_role": "paragraph",
                "source_nodes": [
                    {
                        "node_id": "p1-b1-l0",
                        "role": "paragraph",
                        "original": "Data collected across three independent cancer cell lines.",
                    }
                ],
            },
            {
                "item_id": "p1-b2-g0",
                "page_idx": 0,
                "source_text": "The cells were cultured according to standard laboratory protocol.",
                "bbox": [40.0, 150.0, 280.0, 220.0],
                "layout_role": "paragraph",
                "source_nodes": [
                    {
                        "node_id": "p1-b2-l0",
                        "role": "paragraph",
                        "original": "The cells were cultured according to standard laboratory protocol.",
                    }
                ],
            },
        ]

        classified = classify_caption_continuations(items)

        # Primary Figure 1 caption must be tagged as caption
        self.assertEqual(classified[0]["layout_role"], "caption")
        self.assertEqual(classified[0]["source_nodes"][0]["role"], "caption")

        # Paired horizontal continuation must be tagged as caption
        self.assertEqual(classified[1]["layout_role"], "caption")
        self.assertEqual(classified[1]["source_nodes"][0]["role"], "caption")

        # Unrelated body text must remain paragraph
        self.assertEqual(classified[2]["layout_role"], "paragraph")
        self.assertEqual(classified[2]["source_nodes"][0]["role"], "paragraph")

    # Backward compatibility alias
    test_table_caption_and_horizontal_continuation_tagging = (
        test_01_table_caption_and_horizontal_continuation
    )

    def test_decimal_and_range_prose_isolation_strict(self):
        """Prose starting with decimal tables or range figures must never match caption regex."""
        prose_cases = [
            "Table 1.1 shows that our method achieves superior accuracy across all benchmarks.",
            "Table 2.1 presents the baseline experimental results.",
            "Figure 1.2 demonstrates that performance increases monotonically.",
            "Figure 1-3 show significant improvement across benchmarks.",
            "Figure 1–3 show significant improvement across benchmarks.",
            "Figure S8c–f), together with the second panel of each diagram, uses green triangles.",
            "In Figure 2.3, we plot the loss curves across training epochs.",
            "Table 1–3 present the detailed numerical comparisons for each ablation.",
            "Scheme 3.1 describes the catalytic cycle in detail.",
        ]
        for prose in prose_cases:
            with self.subTest(prose=prose):
                self.assertIsNone(
                    _CAPTION_PREFIX_RE.match(prose),
                    f"Regex falsely matched prose: {prose}",
                )
                item = {
                    "item_id": "p",
                    "bbox": [50.0, 50.0, 250.0, 80.0],
                    "source_text": prose,
                    "layout_role": "paragraph",
                    "source_nodes": [
                        {"node_id": "n", "role": "paragraph", "original": prose}
                    ],
                }
                res = classify_caption_continuations([item])
                self.assertEqual(res[0]["layout_role"], "paragraph")
                self.assertEqual(res[0]["source_nodes"][0]["role"], "paragraph")

    def test_footnote_is_not_swallowed_as_caption_continuation(self):
        """Footnotes positioned close below a caption retain their footnote role."""
        items = [
            {
                "item_id": "c",
                "layout_role": "caption",
                "source_text": "Figure 1: Test architecture overview.",
                "bbox": [50.0, 400.0, 250.0, 450.0],
                "source_nodes": [{"role": "caption", "original": "Figure 1..."}],
            },
            {
                "item_id": "fn",
                "layout_role": "footnote",
                "source_text": "* Corresponding author note.",
                "bbox": [50.0, 458.0, 250.0, 475.0],
                "source_nodes": [
                    {"role": "footnote", "original": "* Corresponding author note."}
                ],
            },
        ]
        res = classify_caption_continuations(items)
        self.assertEqual(res[0]["layout_role"], "caption")
        self.assertEqual(res[1]["layout_role"], "footnote")
        self.assertEqual(res[1]["source_nodes"][0]["role"], "footnote")

    def test_table_caption_does_not_tether_cross_column(self):
        """Table captions in multi-column layouts do not swallow adjacent column text."""
        items = [
            {
                "item_id": "c",
                "bbox": [50.0, 72.0, 250.0, 100.0],
                "source_text": "Table 1: Hyperparameters.",
                "layout_role": "paragraph",
                "source_nodes": [{"role": "paragraph"}],
            },
            {
                "item_id": "b",
                "bbox": [300.0, 72.0, 500.0, 150.0],
                "source_text": "Regular body text.",
                "layout_role": "paragraph",
                "source_nodes": [{"role": "paragraph"}],
            },
        ]
        res = classify_caption_continuations(items)
        self.assertEqual(res[0]["layout_role"], "caption")
        self.assertEqual(res[1]["layout_role"], "paragraph")

    def test_table_caption_delimiters_and_supplementary_numbering(self):
        """Table and figure caption regex recognizes colon, pipe, period, and supplementary numbering."""
        variants = [
            ("Table 1: Summary of measured binding affinities.", "colon"),
            ("Table 2 | Kinetic parameters and rate constants.", "pipe"),
            ("Table 3. Experimental conditions and buffer formulations.", "dot"),
            (
                "Table S1: Supplementary peptide screening library.",
                "supplementary_table",
            ),
            ("Figure S2: Additional Western blot gel lanes.", "supplementary_figure"),
            (
                "Table IV: Baseline demographic comparison across cohorts.",
                "roman_numeral",
            ),
            ("Table 12: Demographics of the clinical study cohorts.", "multi_digit"),
            ("图 1: 神经网络结构全景图。", "cjk_figure"),
            ("表 1. 实验指标评估对比。", "cjk_table_dot"),
            ("表1：模型超参数详细配置表。", "cjk_table_colon"),
            ("Table 1", "standalone_label"),
            (
                "Table S1-S3: Supplementary data tables describing patient cohorts.",
                "supplementary_table_range",
            ),
            (
                "Figure S1-S4: Dose-response curves across cell lines.",
                "supplementary_figure_range",
            ),
            ("Tab. S1-S2: Kinetic measurements.", "supplementary_tab_abbrev_range"),
            (
                "Fig. S1-S3 | High-resolution cryo-EM density maps.",
                "supplementary_fig_pipe_range",
            ),
        ]

        for text, desc in variants:
            with self.subTest(delimiter=desc, text=text):
                self.assertIsNotNone(
                    _CAPTION_PREFIX_RE.match(text), f"Regex failed to match: {text}"
                )
                item = {
                    "item_id": "p1-test-0",
                    "page_idx": 0,
                    "source_text": text,
                    "bbox": [40.0, 50.0, 300.0, 90.0],
                    "layout_role": "paragraph",
                    "source_nodes": [
                        {"node_id": "n0", "role": "paragraph", "original": text}
                    ],
                }
                res = classify_caption_continuations([item])
                self.assertEqual(
                    res[0]["layout_role"],
                    "caption",
                    f"Failed to identify table caption for: {text}",
                )
                self.assertEqual(res[0]["source_nodes"][0]["role"], "caption")

    def test_prose_mentioning_table_is_not_classified_as_caption(self):
        """Prose referring to tables (e.g. 'The data in Table 1') or words like 'Tablets' must not be tagged."""
        prose_samples = [
            "The data in Table 1 demonstrates significant binding enhancement.",
            "As observed in Table 2, the rate constants remain unchanged.",
            "Table 1 shows that our model outperforms all competing baselines.",
            "Figure 1 illustrates the overall workflow architecture.",
            "Tablets were administered once daily for a period of 14 days.",
            "Tableware was autoclaved before commencing cell culture procedures.",
            "In Table 1, we summarize the benchmark evaluation metrics.",
        ]

        for text in prose_samples:
            with self.subTest(prose=text):
                self.assertIsNone(
                    _CAPTION_PREFIX_RE.match(text),
                    f"Regex falsely matched prose: {text}",
                )
                item = {
                    "item_id": "p1-prose-0",
                    "page_idx": 0,
                    "source_text": text,
                    "bbox": [40.0, 50.0, 300.0, 90.0],
                    "layout_role": "paragraph",
                    "source_nodes": [
                        {"node_id": "n0", "role": "paragraph", "original": text}
                    ],
                }
                res = classify_caption_continuations([item])
                self.assertEqual(
                    res[0]["layout_role"],
                    "paragraph",
                    f"Falsely classified prose as caption: {text}",
                )
                self.assertEqual(res[0]["source_nodes"][0]["role"], "paragraph")

    def test_vertical_caption_continuation_tethering(self):
        """Vertical split legend fragments in the same column are iteratively tethered to primary caption."""
        items = [
            {
                "item_id": "p1-cap-1",
                "page_idx": 0,
                "source_text": "Figure 1: Architecture of the transformer model.",
                "bbox": [50.0, 100.0, 250.0, 130.0],
                "layout_role": "paragraph",
                "source_nodes": [
                    {"node_id": "n1", "role": "paragraph", "original": "Figure 1: ..."}
                ],
            },
            {
                "item_id": "p1-cap-2",
                "page_idx": 0,
                "source_text": "(a) Multi-head self-attention module. (b) Feed-forward sub-layer.",
                "bbox": [50.0, 135.0, 250.0, 170.0],
                "layout_role": "paragraph",
                "source_nodes": [
                    {"node_id": "n2", "role": "paragraph", "original": "(a) ..."}
                ],
            },
            {
                "item_id": "p1-cap-3",
                "page_idx": 0,
                "source_text": "(c) Residual connection and layer normalization.",
                "bbox": [50.0, 175.0, 250.0, 205.0],
                "layout_role": "paragraph",
                "source_nodes": [
                    {"node_id": "n3", "role": "paragraph", "original": "(c) ..."}
                ],
            },
            {
                "item_id": "p1-body-1",
                "page_idx": 0,
                "source_text": "The model was trained on 8 NVIDIA A100 GPUs using AdamW optimizer.",
                "bbox": [50.0, 230.0, 250.0, 280.0],
                "layout_role": "paragraph",
                "source_nodes": [
                    {"node_id": "n4", "role": "paragraph", "original": "The model ..."}
                ],
            },
        ]

        classified = classify_caption_continuations(items)

        # Primary caption and both vertical continuations are tethered as caption
        self.assertEqual(classified[0]["layout_role"], "caption")
        self.assertEqual(classified[1]["layout_role"], "caption")
        self.assertEqual(classified[2]["layout_role"], "caption")

        # Node roles updated
        self.assertEqual(classified[0]["source_nodes"][0]["role"], "caption")
        self.assertEqual(classified[1]["source_nodes"][0]["role"], "caption")
        self.assertEqual(classified[2]["source_nodes"][0]["role"], "caption")

        # Distant body text (gap = 25 pt > 15 pt) remains paragraph
        self.assertEqual(classified[3]["layout_role"], "paragraph")
        self.assertEqual(classified[3]["source_nodes"][0]["role"], "paragraph")

    def test_heading_is_not_swallowed_as_caption_continuation(self):
        """Even if physically adjacent below a caption, an item with layout_role='heading' is not converted."""
        items = [
            {
                "item_id": "p1-cap-1",
                "page_idx": 0,
                "source_text": "Table 1: Hyperparameter configurations.",
                "bbox": [50.0, 100.0, 250.0, 130.0],
                "layout_role": "caption",
                "source_nodes": [{"node_id": "n1", "role": "caption"}],
            },
            {
                "item_id": "p1-head-1",
                "page_idx": 0,
                "source_text": "2. Methodology",
                "bbox": [50.0, 135.0, 250.0, 155.0],
                "layout_role": "heading",
                "source_nodes": [{"node_id": "n2", "role": "heading"}],
            },
        ]

        classified = classify_caption_continuations(items)
        self.assertEqual(classified[1]["layout_role"], "heading")
        self.assertEqual(classified[1]["source_nodes"][0]["role"], "heading")

    def test_unusual_caption_formats_regex_and_classification(self):
        """Verify unusual caption formats specified in dispatch match regex and are classified as caption."""
        test_cases = [
            (
                "Figure 1a-c:",
                "Figure 1a-c: Overview of architecture and ablation stages.",
            ),
            (
                "Table S1-S3:",
                "Table S1-S3: Supplementary data tables describing patient cohorts.",
            ),
            (
                "Box 1.2 —",
                "Box 1.2 — Key definitions, notations, and theoretical assumptions.",
            ),
            (
                "Scheme 1A.",
                "Scheme 1A. Synthetic route for intermediate macrolide core.",
            ),
            ("附图 1-1：", "附图 1-1：系统总体架构图及各模块数据交互流向。"),
        ]

        for label, text in test_cases:
            with self.subTest(label=label, text=text):
                m = _CAPTION_PREFIX_RE.match(text)
                self.assertIsNotNone(
                    m,
                    f"Regex failed to match unusual caption format: {label} in {text!r}",
                )
                item = {
                    "item_id": label,
                    "bbox": [50.0, 50.0, 250.0, 90.0],
                    "source_text": text,
                    "layout_role": "paragraph",
                    "source_nodes": [
                        {
                            "node_id": f"node_{label}",
                            "role": "paragraph",
                            "original": text,
                        }
                    ],
                }
                res = classify_caption_continuations([item])
                classified_role = res[0]["layout_role"]
                self.assertEqual(
                    classified_role,
                    "caption",
                    f"Item with prefix {label} was not classified as caption!",
                )
                self.assertEqual(res[0]["source_nodes"][0]["role"], "caption")

    def test_supplementary_range_variants(self):
        """Verify various supplementary range conventions common in scientific literature."""
        variants = [
            ("Table S1-S3:", "Table S1-S3: Summary of clinical parameters."),
            ("Table S1–S3:", "Table S1–S3: Summary of clinical parameters."),  # En-dash
            ("Figure S1-S4:", "Figure S1-S4: Dose-response curves across cell lines."),
            (
                "Figure S1–S4:",
                "Figure S1–S4: Dose-response curves across cell lines.",
            ),  # En-dash
            ("Table S1-3:", "Table S1-3: Supplementary metrics."),
            ("Figure S1-3:", "Figure S1-3: Additional Western blots."),
            ("Tab. S1-S2:", "Tab. S1-S2: Kinetic measurements."),
            ("Fig. S1-S3 |", "Fig. S1-S3 | High-resolution cryo-EM density maps."),
        ]
        for label, text in variants:
            with self.subTest(label=label, text=text):
                m = _CAPTION_PREFIX_RE.match(text)
                self.assertIsNotNone(
                    m, f"Failed to match supplementary range: {text!r}"
                )
                item = {
                    "item_id": f"supp_{label}",
                    "page_idx": 0,
                    "bbox": [50.0, 50.0, 250.0, 90.0],
                    "source_text": text,
                    "layout_role": "paragraph",
                    "source_nodes": [
                        {
                            "node_id": f"node_{label}",
                            "role": "paragraph",
                            "original": text,
                        }
                    ],
                }
                res = classify_caption_continuations([item])
                self.assertEqual(
                    res[0]["layout_role"],
                    "caption",
                    f"Item with prefix {label} was not classified as caption!",
                )
                self.assertEqual(res[0]["source_nodes"][0]["role"], "caption")

    def test_dual_column_top_alignment_figure_caption_does_not_swallow_col2_body(self):
        """Dual-column top-alignment cascade: assert Column 2 body text is NEVER swallowed into caption.

        Scenario:
        In a 2-column paper, Column 1 has a figure caption at the top (y0=72, height=38).
        Column 2 starts at the top margin (y0=72, height=48, delta_height=10 <= 18)
        with independent prose paragraphs.
        Column 2 body paragraphs MUST NOT be swallowed into caption!
        """
        items = [
            {
                "item_id": "col1_fig_caption",
                "bbox": [50.0, 72.0, 250.0, 110.0],  # y0=72, y1=110, height=38
                "source_text": "Figure 1: Architecture of the proposed multi-scale network.",
                "layout_role": "paragraph",
                "source_nodes": [{"node_id": "n1", "role": "paragraph"}],
            },
            {
                "item_id": "col2_body1",
                "bbox": [
                    300.0,
                    72.0,
                    500.0,
                    120.0,
                ],  # y0=72, y1=120, height=48 (delta_h=10 <= 18)
                "source_text": "In this section, we describe the training setup and datasets used.",
                "layout_role": "paragraph",
                "source_nodes": [{"node_id": "n2", "role": "paragraph"}],
            },
            {
                "item_id": "col2_body2",
                "bbox": [
                    300.0,
                    125.0,
                    500.0,
                    200.0,
                ],  # gap = 5pt <= 15pt below col2_body1
                "source_text": "The dataset consists of 100,000 biomedical articles from PubMed.",
                "layout_role": "paragraph",
                "source_nodes": [{"node_id": "n3", "role": "paragraph"}],
            },
            {
                "item_id": "col2_body3",
                "bbox": [
                    300.0,
                    205.0,
                    500.0,
                    280.0,
                ],  # gap = 5pt <= 15pt below col2_body2
                "source_text": "We use AdamW optimizer with learning rate 1e-4 and cosine decay.",
                "layout_role": "paragraph",
                "source_nodes": [{"node_id": "n4", "role": "paragraph"}],
            },
        ]

        res = classify_caption_continuations(items)
        roles = {it["item_id"]: it["layout_role"] for it in res}

        self.assertEqual(roles["col1_fig_caption"], "caption")
        self.assertEqual(
            roles["col2_body1"],
            "paragraph",
            f"col2_body1 was falsely swallowed into caption by side_by_side!",
        )
        self.assertEqual(
            roles["col2_body2"],
            "paragraph",
            f"col2_body2 was falsely swallowed into caption by vertical cascade!",
        )
        self.assertEqual(
            roles["col2_body3"],
            "paragraph",
            f"col2_body3 was falsely swallowed into caption by vertical cascade!",
        )

    def test_dual_column_top_alignment_chinese_figure_caption_does_not_swallow_col2_body(
        self,
    ):
        """Dual-column top-alignment with Chinese figure caption: Column 2 body must NOT be swallowed."""
        items = [
            {
                "item_id": "col1_cjk_fig",
                "bbox": [50.0, 72.0, 250.0, 110.0],
                "source_text": "图 1：网络整体架构示意图。",
                "layout_role": "paragraph",
                "source_nodes": [{"node_id": "n1", "role": "paragraph"}],
            },
            {
                "item_id": "col2_cjk_body1",
                "bbox": [300.0, 72.0, 500.0, 120.0],
                "source_text": "本节详细介绍实验所采用的数据集及预处理流程。",
                "layout_role": "paragraph",
                "source_nodes": [{"node_id": "n2", "role": "paragraph"}],
            },
            {
                "item_id": "col2_cjk_body2",
                "bbox": [300.0, 125.0, 500.0, 200.0],
                "source_text": "所有实验均在8卡A100服务器上独立运行三次并取平均值。",
                "layout_role": "paragraph",
                "source_nodes": [{"node_id": "n3", "role": "paragraph"}],
            },
        ]

        res = classify_caption_continuations(items)
        roles = {it["item_id"]: it["layout_role"] for it in res}

        self.assertEqual(roles["col1_cjk_fig"], "caption")
        self.assertEqual(
            roles["col2_cjk_body1"],
            "paragraph",
            f"col2_cjk_body1 was falsely swallowed into caption!",
        )
        self.assertEqual(
            roles["col2_cjk_body2"],
            "paragraph",
            f"col2_cjk_body2 was falsely swallowed into caption!",
        )

    def test_dual_column_top_alignment_reverse_column_caption(self):
        """Caption in Column 2 must NEVER swallow body text in Column 1."""
        items = [
            {
                "item_id": "col1_body",
                "bbox": [50.0, 72.0, 250.0, 120.0],
                "source_text": "We next evaluated the model on downstream classification benchmarks.",
                "layout_role": "paragraph",
                "source_nodes": [{"node_id": "n1", "role": "paragraph"}],
            },
            {
                "item_id": "col2_fig",
                "bbox": [300.0, 72.0, 500.0, 110.0],
                "source_text": "Figure 2: Downstream evaluation performance across domains.",
                "layout_role": "paragraph",
                "source_nodes": [{"node_id": "n2", "role": "paragraph"}],
            },
        ]

        res = classify_caption_continuations(items)
        roles = {it["item_id"]: it["layout_role"] for it in res}

        self.assertEqual(roles["col1_body"], "paragraph")
        self.assertEqual(roles["col2_fig"], "caption")

    def test_valid_nature_style_two_column_figure_legend_preserved(self):
        """Legitimate two-column spanning figure legend (e.g. Nature layout) is correctly tethered."""
        items = [
            {
                "item_id": "fig_left",
                "bbox": [40.0, 50.0, 290.0, 166.0],
                "source_text": "Fig. 5 | Cell targeting and scavenging in vivo.",
                "layout_role": "paragraph",
                "source_nodes": [{"node_id": "n1", "role": "paragraph"}],
            },
            {
                "item_id": "fig_right",
                "bbox": [306.0, 50.0, 560.0, 166.0],
                "source_text": "Cy5.5 labelled particles and control groups.",
                "layout_role": "paragraph",
                "source_nodes": [{"node_id": "n2", "role": "paragraph"}],
            },
            {
                "item_id": "unrelated_body",
                "bbox": [40.0, 190.0, 290.0, 350.0],
                "source_text": "The cells were cultured according to standard laboratory protocol.",
                "layout_role": "paragraph",
                "source_nodes": [{"node_id": "n3", "role": "paragraph"}],
            },
        ]

        res = classify_caption_continuations(items)
        roles = {it["item_id"]: it["layout_role"] for it in res}

        self.assertEqual(roles["fig_left"], "caption")
        self.assertEqual(roles["fig_right"], "caption")
        self.assertEqual(roles["unrelated_body"], "paragraph")


class TestCaptionLeadingClampingAndTypography(unittest.TestCase):
    """Test Suite 2: Caption line-height clamping and readability floors."""

    def test_caption_leading_floor_clamping_at_or_above_035(self):
        """Caption blocks must clamp fit_min_leading_em >= 0.35em across various leading inputs."""
        test_leadings = [0.10, 0.15, 0.20, 0.25, 0.30, 0.34, 0.35, 0.40]

        for input_leading in test_leadings:
            with self.subTest(input_leading=input_leading):
                item = {
                    "layout_role": "caption",
                    "source_text": "Table 1: Test caption.",
                }
                font_size_pt, resolved_leading = local_block_typography(
                    item, 8.5, input_leading
                )

                # Resolved leading in local_block_typography must be >= CAPTION_MIN_LEADING_EM (0.35)
                self.assertGreaterEqual(
                    resolved_leading,
                    CAPTION_MIN_LEADING_EM,
                    f"local_block_typography did not clamp caption leading for input {input_leading}",
                )

                # Worker emit fit_min_leading_em calculation
                role = item.get("layout_role")
                fit_min_leading_em = (
                    0.70
                    if role == "heading"
                    else (
                        CAPTION_MIN_LEADING_EM
                        if role == "caption"
                        else max(0.20, min(resolved_leading, 0.35))
                    )
                )

                self.assertGreaterEqual(
                    fit_min_leading_em,
                    0.35,
                    f"Caption fit_min_leading_em was not clamped to >= 0.35em for input {input_leading}",
                )

    def test_caption_vs_body_leading_clamping_divergence(self):
        """Body text allows fit_min_leading_em down to 0.20-0.25, whereas captions are clamped >= 0.35."""
        body_item = {"layout_role": "paragraph", "source_text": "Body paragraph text."}
        caption_item = {
            "layout_role": "caption",
            "source_text": "Table 1: Caption text.",
        }

        input_leading = 0.25
        _, body_lead = local_block_typography(body_item, 9.0, input_leading)
        _, cap_lead = local_block_typography(caption_item, 8.0, input_leading)

        # Body paragraph allows compact leading 0.25
        self.assertEqual(body_lead, 0.25)
        # Caption leading is clamped to at least 0.35
        self.assertGreaterEqual(cap_lead, 0.35)

        body_fit_min = max(0.20, min(body_lead, 0.35))
        cap_fit_min = CAPTION_MIN_LEADING_EM

        self.assertLess(
            body_fit_min, 0.30, "Body paragraph should allow compact leading"
        )
        self.assertGreaterEqual(
            cap_fit_min, 0.35, "Caption must enforce leading floor >= 0.35"
        )

    def test_caption_readability_floor_in_audit(self):
        """Captions enforce an 8.0 pt readability floor in page_quality audit."""
        caption_item = {
            "item_id": "p1-c0-g0",
            "page_idx": 0,
            "source_text": "Table 1: Model parameters.",
            "translated_text": "表1：模型参数。",
            "bbox": [40, 50, 200, 80],
            "layout_role": "caption",
        }

        # 8.0 pt observation: passes font floor
        obs_pass = {
            "paragraph_id": caption_item["item_id"],
            "content_bbox": [40, 50, 200, 80],
            "cover_bbox": [40, 50, 200, 80],
            "actual_bbox": [40, 50, 200, 80],
            "text": "表1：模型参数。",
            "font_size_pt": 8.0,
            "formula_positions": [],
        }
        report_pass = page_quality(1, [0, 0, 300, 300], [caption_item], [obs_pass])
        self.assertNotIn("small_font", {i["type"] for i in report_pass["issues"]})

        # 7.5 pt observation: fails caption 8.0 pt floor
        obs_fail = dict(obs_pass, font_size_pt=7.5)
        report_fail = page_quality(1, [0, 0, 300, 300], [caption_item], [obs_fail])
        small_font_issues = [
            i for i in report_fail["issues"] if i["type"] == "small_font"
        ]
        self.assertEqual(len(small_font_issues), 1)
        self.assertEqual(small_font_issues[0]["evidence"]["minimum_pt"], 8)


class TestBoundedRepairAdaptiveLeading(unittest.TestCase):
    """Test Suite 3: bounded_repair leading micro-adjustment near obstacles and margins."""

    def test_bounded_repair_leading_micro_adjustment_near_footnote_obstacle(self):
        """When downward expansion is blocked by a footnote obstacle, bounded_repair micro-adjusts leading_em."""
        para_item = {
            "item_id": "p1-b0-g0",
            "page_idx": 0,
            "source_text": "Paragraph overflowing into footnote territory with multiple wrapped lines of scientific text.",
            "translated_text": "长段落翻译文字，稍有换行溢出，下方紧邻正文脚注，无法向下扩展边框。本段包含多行正文内容。",
            "bbox": [50.0, 100.0, 250.0, 160.0],
            "layout_role": "paragraph",
            "source_nodes": [
                {"node_id": "p1-b0-l0", "role": "paragraph", "original": "Source text."}
            ],
        }
        footnote_item = {
            "item_id": "p1-b1-g0",
            "page_idx": 0,
            "source_text": "1. Corresponding author email.",
            "translated_text": "1. 通讯作者邮箱。",
            "bbox": [50.0, 165.0, 250.0, 195.0],
            "layout_role": "footnote",
            "source_nodes": [
                {
                    "node_id": "p1-b1-l0",
                    "role": "footnote",
                    "original": "Footnote text.",
                }
            ],
        }

        # Observation: paragraph actual_bbox extends to y1=172 (12 pt overflow into footnote region)
        para_obs = {
            "paragraph_id": para_item["item_id"],
            "content_bbox": [50.0, 100.0, 250.0, 160.0],
            "cover_bbox": [50.0, 100.0, 250.0, 160.0],
            "actual_bbox": [50.0, 100.0, 250.0, 172.0],
            "text": para_item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "formula_positions": [],
        }
        footnote_obs = {
            "paragraph_id": footnote_item["item_id"],
            "content_bbox": [50.0, 165.0, 250.0, 195.0],
            "cover_bbox": [50.0, 165.0, 250.0, 195.0],
            "actual_bbox": [50.0, 165.0, 250.0, 195.0],
            "text": footnote_item["translated_text"],
            "font_size_pt": 7.5,
            "actual_line_step_pt": 9.5,
            "formula_positions": [],
        }

        # Page quality reports text_overflow on paragraph
        report = page_quality(
            1, [0, 0, 300, 300], [para_item, footnote_item], [para_obs, footnote_obs]
        )
        self.assertIn("text_overflow", {i["type"] for i in report["issues"]})

        spec = {
            "pages": {"0": [para_item, footnote_item]},
            "preserved_regions": [],
            "ledger": {
                "nodes": [
                    {
                        "paragraph_id": para_item["item_id"],
                        "node_id": "p1-b0-l0",
                        "disposition": "translate",
                        "page": 1,
                    },
                    {
                        "paragraph_id": footnote_item["item_id"],
                        "node_id": "p1-b1-l0",
                        "disposition": "translate",
                        "page": 1,
                    },
                ]
            },
        }

        revised_spec, changes = bounded_repair({"pages": [report]}, spec, round=1)

        # Must propose a repair change
        self.assertGreaterEqual(
            len(changes),
            1,
            "bounded_repair failed to propose a candidate repair near footnote obstacle",
        )
        repaired_para = next(
            i
            for i in revised_spec["pages"]["0"]
            if i["item_id"] == para_item["item_id"]
        )

        # render_override['leading_em'] must be micro-adjusted
        self.assertIn("render_override", repaired_para)
        self.assertIn("leading_em", repaired_para["render_override"])
        leading = repaired_para["render_override"]["leading_em"]
        # Respect body readability floor (>= 0.40) and compress from nominal 0.65
        self.assertLess(
            leading, 0.60, f"Expected micro-adjusted leading < 0.60, got {leading}"
        )
        self.assertGreaterEqual(
            leading, 0.40, f"Expected leading >= body floor 0.40, got {leading}"
        )

        # Clamped content_bbox must NOT collide with footnote at y=165
        content_bbox = repaired_para["render_override"].get(
            "content_bbox", repaired_para["bbox"]
        )
        self.assertLessEqual(
            content_bbox[3],
            165.0,
            f"Repaired content_bbox collided with footnote: {content_bbox}",
        )

        # Simulated re-audit: with tightened leading, paragraph text height fits within bounds
        repaired_para_obs = dict(para_obs, actual_bbox=[50.0, 100.0, 250.0, 160.0])
        post_report = page_quality(
            1,
            [0, 0, 300, 300],
            [repaired_para, footnote_item],
            [repaired_para_obs, footnote_obs],
        )
        post_issue_types = {i["type"] for i in post_report["issues"]}
        self.assertNotIn(
            "text_overflow",
            post_issue_types,
            "text_overflow was not eliminated after micro-adjustment",
        )
        self.assertNotIn(
            "paragraph_collision",
            post_issue_types,
            "Collided with footnote obstacle after repair",
        )

    def test_bounded_repair_leading_micro_adjustment_near_bottom_margin(self):
        """When downward expansion is prohibited by page bottom margin, bounded_repair tightens leading_em."""
        para_item = {
            "item_id": "p1-b9-g0",
            "page_idx": 0,
            "source_text": "Multi-line paragraph overflowing page bottom margin with several lines of translated text.",
            "translated_text": "页底末尾的多行段落文字，由于翻译后文本扩展导致超出页面下边距限制，需要通过微调行距进行压缩适配。",
            "bbox": [40.0, 250.0, 260.0, 285.0],
            "layout_role": "paragraph",
            "source_nodes": [
                {"node_id": "p1-b9-l0", "role": "paragraph", "original": "Bottom text."}
            ],
        }
        # Actual renders to y1=308 (exceeds page height 300 by 8 pt)
        para_obs = {
            "paragraph_id": para_item["item_id"],
            "content_bbox": [40.0, 250.0, 260.0, 285.0],
            "cover_bbox": [40.0, 250.0, 260.0, 285.0],
            "actual_bbox": [40.0, 250.0, 260.0, 308.0],
            "text": para_item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "formula_positions": [],
        }

        page_rect = [0, 0, 300, 300]
        report = page_quality(1, page_rect, [para_item], [para_obs])
        self.assertIn("text_overflow", {i["type"] for i in report["issues"]})
        self.assertIn("page_overflow", {i["type"] for i in report["issues"]})

        spec = {
            "pages": {"0": [para_item]},
            "preserved_regions": [],
            "ledger": {
                "nodes": [
                    {
                        "paragraph_id": para_item["item_id"],
                        "node_id": "p1-b9-l0",
                        "disposition": "translate",
                        "page": 1,
                    }
                ]
            },
        }

        revised_spec, changes = bounded_repair({"pages": [report]}, spec, round=1)

        self.assertGreaterEqual(
            len(changes),
            1,
            "bounded_repair failed to propose micro-adjustment at page bottom",
        )
        repaired_para = revised_spec["pages"]["0"][0]
        self.assertIn("render_override", repaired_para)
        self.assertIn("leading_em", repaired_para["render_override"])
        leading = repaired_para["render_override"]["leading_em"]
        self.assertLess(leading, 0.60)
        self.assertGreaterEqual(leading, 0.40)

        # Clamped content_bbox must remain within page bounds y1 <= 300
        content_bbox = repaired_para["render_override"].get(
            "content_bbox", repaired_para["bbox"]
        )
        self.assertLessEqual(content_bbox[3], 300.0)

    def test_bounded_repair_caption_adaptive_leading_respects_caption_floor(self):
        """When caption overflows near an obstacle, leading is micro-adjusted respecting the >= 0.35 caption floor."""
        caption_item = {
            "item_id": "p1-cap-ovf",
            "page_idx": 0,
            "source_text": "Figure 1: Comprehensive benchmark evaluations of multi-task learning across domains.",
            "translated_text": "图 1：跨领域多任务学习的综合基准评估结果。包含详细的各指标对照分析。",
            "bbox": [40.0, 100.0, 260.0, 140.0],
            "layout_role": "caption",
            "source_nodes": [{"node_id": "n-cap", "role": "caption"}],
        }
        obstacle_item = {
            "item_id": "p1-obs-1",
            "page_idx": 0,
            "source_text": "Obstacle text below.",
            "translated_text": "下方障碍文本。",
            "bbox": [40.0, 145.0, 260.0, 180.0],
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-obs", "role": "paragraph"}],
        }
        cap_obs = {
            "paragraph_id": caption_item["item_id"],
            "content_bbox": [40.0, 100.0, 260.0, 140.0],
            "cover_bbox": [40.0, 100.0, 260.0, 140.0],
            "actual_bbox": [40.0, 100.0, 260.0, 147.0],
            "text": caption_item["translated_text"],
            "font_size_pt": 8.0,
            "actual_line_step_pt": 11.0,
            "requested_leading_em": 0.50,
            "formula_positions": [],
        }
        obs_obs = {
            "paragraph_id": obstacle_item["item_id"],
            "content_bbox": [40.0, 145.0, 260.0, 180.0],
            "cover_bbox": [40.0, 145.0, 260.0, 180.0],
            "actual_bbox": [40.0, 145.0, 260.0, 180.0],
            "text": obstacle_item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "formula_positions": [],
        }

        report = page_quality(
            1, [0, 0, 300, 300], [caption_item, obstacle_item], [cap_obs, obs_obs]
        )
        spec = {"pages": {"0": [caption_item, obstacle_item]}, "preserved_regions": []}

        revised, changes = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertGreaterEqual(len(changes), 1)
        repaired_cap = revised["pages"]["0"][0]
        leading = repaired_cap["render_override"]["leading_em"]
        self.assertLess(leading, 0.50)
        self.assertGreaterEqual(
            leading,
            0.35,
            f"Caption leading must not drop below 0.35 floor, got {leading}",
        )
        content_bbox = repaired_cap["render_override"]["content_bbox"]
        self.assertLessEqual(content_bbox[3], 145.0)

    def test_bounded_repair_single_line_overflow_preserves_fallback(self):
        """Single-line text (N=1) cannot compress inter-line leading; Round 2 falls back cleanly."""
        item = {
            "item_id": "p1-b1-single",
            "page_idx": 0,
            "source_text": "Short text with math {v100}.",
            "translated_text": "单行公式 {v100}。",
            "bbox": [20.0, 20.0, 180.0, 45.0],
            "layout_role": "paragraph",
            "inline_math": [
                {
                    "token": "{v100}",
                    "asset": "math-0-v100",
                    "bbox": [30, 22, 45, 32],
                    "height_em": 0.8,
                }
            ],
            "source_nodes": [{"node_id": "n1", "role": "paragraph"}],
        }
        obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": [20.0, 20.0, 180.0, 45.0],
            "cover_bbox": [20.0, 20.0, 180.0, 45.0],
            "actual_bbox": [20.0, 20.0, 180.0, 58.0],
            "text": item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "formula_positions": [{"asset": "math-0-v100", "bbox": [30, 22, 45, 32]}],
        }
        report = page_quality(1, [0, 0, 200, 200], [item], [obs])
        spec = {
            "pages": {"0": [item]},
            "preserved_regions": [{"page": 1, "bbox": [20.0, 46.0, 180.0, 70.0]}],
            "ledger": {
                "nodes": [
                    {
                        "paragraph_id": item["item_id"],
                        "node_id": "n1",
                        "disposition": "translate",
                        "page": 1,
                    }
                ]
            },
        }

        # Round 1: cannot compress single line, no changes
        _, changes_r1 = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(len(changes_r1), 0)

        # Round 2: falls back to preservation
        revised_r2, changes_r2 = bounded_repair({"pages": [report]}, spec, round=2)
        self.assertEqual(len(changes_r2), 1)
        self.assertEqual(changes_r2[0]["action"], "fallback_preserve")
        self.assertTrue(
            any(
                p.get("reason") == "unsafe_inline_math_overflow"
                for p in revised_r2["preserved_regions"]
            )
        )

    def test_bounded_repair_fallback_preserve_when_leading_cannot_resolve_extreme_overflow(
        self,
    ):
        """When an extreme overflow cannot be resolved even by minimum leading, round 2 cleanly falls back to preservation."""
        item = {
            "item_id": "p1-b10-g0",
            "page_idx": 0,
            "source_text": "Extreme overflow source paragraph.",
            "translated_text": "这是一段极长极长极度延展的译文，溢出量极大，无论如何压缩行距都无法容纳。",
            "bbox": [50.0, 100.0, 250.0, 120.0],  # only 20 pt height
            "layout_role": "paragraph",
            "inline_math": [
                {"token": "{v100}", "asset": "math-0-v100", "bbox": [60, 105, 75, 115]}
            ],
            "source_nodes": [
                {
                    "node_id": "p1-b10-l0",
                    "role": "paragraph",
                    "original": "Extreme overflow source.",
                }
            ],
        }
        # Actual renders to y1=190 (70 pt height in 20 pt box, blocked by obstacle at 122)
        obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": [50.0, 100.0, 250.0, 120.0],
            "cover_bbox": [50.0, 100.0, 250.0, 120.0],
            "actual_bbox": [50.0, 100.0, 250.0, 190.0],
            "text": item["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [{"asset": "math-0-v100", "bbox": [60, 105, 75, 115]}],
        }

        report = page_quality(1, [0, 0, 300, 300], [item], [obs])
        spec = {
            "pages": {"0": [item]},
            "preserved_regions": [{"page": 1, "bbox": [50.0, 122.0, 250.0, 180.0]}],
            "ledger": {
                "nodes": [
                    {
                        "paragraph_id": item["item_id"],
                        "node_id": "p1-b10-l0",
                        "disposition": "translate",
                        "page": 1,
                    }
                ]
            },
        }

        revised_r2, changes_r2 = bounded_repair({"pages": [report]}, spec, round=2)
        self.assertEqual(len(changes_r2), 1)
        self.assertEqual(changes_r2[0]["action"], "fallback_preserve")
        self.assertEqual(revised_r2["ledger"]["nodes"][0]["disposition"], "preserve")
        self.assertTrue(
            any(
                p.get("reason") == "unsafe_inline_math_overflow"
                for p in revised_r2["preserved_regions"]
            )
        )

    def test_bounded_repair_overlapping_obstacle_zero_gap_adaptive_leading(self):
        """When an obstacle overlaps the box bottom (y0 < box.y1), safe_gap is 0 and leading compresses without downward expansion."""
        para_item = {
            "item_id": "p1-b0-overlap",
            "page_idx": 0,
            "source_text": "Line 1\nLine 2\nLine 3",
            "translated_text": "第1行\n第2行\n第3行",
            "bbox": [50.0, 100.0, 250.0, 160.0],
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-p0", "role": "paragraph"}],
        }
        obs_item = {
            "item_id": "p1-obs-overlap",
            "page_idx": 0,
            "source_text": "Obstacle block",
            "translated_text": "障碍块",
            "bbox": [50.0, 158.0, 250.0, 190.0],  # y0=158 penetrates box.y1=160
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-obs0", "role": "paragraph"}],
        }
        para_obs = {
            "paragraph_id": para_item["item_id"],
            "content_bbox": [50.0, 100.0, 250.0, 160.0],
            "cover_bbox": [50.0, 100.0, 250.0, 160.0],
            "actual_bbox": [50.0, 100.0, 250.0, 162.0],  # 2 pt overflow
            "text": para_item["translated_text"],
            "font_size_pt": 9.0,
            "actual_line_step_pt": 12.0,
            "requested_leading_em": 0.65,
            "formula_positions": [],
        }
        obs_obs = {
            "paragraph_id": obs_item["item_id"],
            "content_bbox": [50.0, 158.0, 250.0, 190.0],
            "cover_bbox": [50.0, 158.0, 250.0, 190.0],
            "actual_bbox": [50.0, 158.0, 250.0, 190.0],
            "text": obs_item["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [],
        }

        report = page_quality(
            1, [0, 0, 300, 300], [para_item, obs_item], [para_obs, obs_obs]
        )
        spec = {
            "pages": {"0": [para_item, obs_item]},
            "preserved_regions": [],
            "ledger": {"nodes": []},
        }

        revised, changes = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(len(changes), 1)
        override = revised["pages"]["0"][0]["render_override"]

        # content_bbox must NOT have expanded downward past box.y1 = 160.0
        self.assertLessEqual(override["content_bbox"][3], 160.0)
        # Leading must be compressed from nominal 0.65 down towards floor >= 0.40
        self.assertLess(override["leading_em"], 0.65)
        self.assertGreaterEqual(override["leading_em"], 0.40)

    def test_bounded_repair_overlapping_obstacle_unresolvable_triggers_round2_fallback(
        self,
    ):
        """When an obstacle overlaps the box bottom and overflow exceeds leading compression capacity, Round 2 falls back cleanly."""
        para_item = {
            "item_id": "p1-b-massive-ovf",
            "page_idx": 0,
            "source_text": "Extreme overflow text with inline math {v100}.",
            "translated_text": "极长溢出文本，包含数学公式 {v100}。",
            "bbox": [50.0, 100.0, 250.0, 120.0],  # only 20 pt height
            "layout_role": "paragraph",
            "inline_math": [
                {"token": "{v100}", "asset": "m100", "bbox": [60, 105, 75, 115]}
            ],
            "source_nodes": [{"node_id": "n-p-mass", "role": "paragraph"}],
        }
        obs_item = {
            "item_id": "p1-obs-block",
            "page_idx": 0,
            "source_text": "Obstacle",
            "bbox": [50.0, 118.0, 250.0, 150.0],  # overlaps at 118
            "layout_role": "paragraph",
            "source_nodes": [{"node_id": "n-obs", "role": "paragraph"}],
        }
        para_obs = {
            "paragraph_id": para_item["item_id"],
            "content_bbox": [50.0, 100.0, 250.0, 120.0],
            "cover_bbox": [50.0, 100.0, 250.0, 120.0],
            "actual_bbox": [50.0, 100.0, 250.0, 180.0],  # 60 pt overflow
            "text": para_item["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [{"asset": "m100", "bbox": [60, 105, 75, 115]}],
        }
        obs_obs = {
            "paragraph_id": obs_item["item_id"],
            "content_bbox": [50.0, 118.0, 250.0, 150.0],
            "cover_bbox": [50.0, 118.0, 250.0, 150.0],
            "actual_bbox": [50.0, 118.0, 250.0, 150.0],
            "text": "Obstacle",
            "font_size_pt": 9.0,
            "formula_positions": [],
        }

        report = page_quality(
            1, [0, 0, 300, 300], [para_item, obs_item], [para_obs, obs_obs]
        )
        spec = {
            "pages": {"0": [para_item, obs_item]},
            "preserved_regions": [],
            "ledger": {
                "nodes": [
                    {
                        "node_id": "n-p-mass",
                        "paragraph_id": "p1-b-massive-ovf",
                        "disposition": "translate",
                        "page": 1,
                    }
                ]
            },
        }

        # Round 1: cannot compress, leaves unadjusted
        _, ch1 = bounded_repair({"pages": [report]}, spec, round=1)
        self.assertEqual(len(ch1), 0)

        # Round 2: falls back cleanly to preservation
        rev2, ch2 = bounded_repair({"pages": [report]}, spec, round=2)
        self.assertEqual(len(ch2), 1)
        self.assertEqual(ch2[0]["action"], "fallback_preserve")
        self.assertEqual(rev2["ledger"]["nodes"][0]["disposition"], "preserve")
        self.assertTrue(
            any(
                p["paragraph_id"] == "p1-b-massive-ovf"
                for p in rev2["preserved_regions"]
            )
        )


class TestQualityInvariantsAndNodeLedger(unittest.TestCase):
    """Test Suite 4: Invariant validation for zero critical defects and 100% node ledger preservation."""

    def test_invariant_zero_critical_defects_gate(self):
        """A well-typeset document produces zero critical defects and passes the export audit gate."""
        item = {
            "item_id": "p1-b0-g0",
            "page_idx": 0,
            "source_text": "Valid typeset text.",
            "translated_text": "合规排版的正文文本。",
            "bbox": [40, 50, 260, 100],
            "layout_role": "paragraph",
            "inline_math": [],
            "quality": {},
        }
        obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": [40, 50, 260, 100],
            "cover_bbox": [40, 50, 260, 100],
            "actual_bbox": [40, 52, 258, 98],
            "text": item["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [],
        }

        report = page_quality(1, [0, 0, 300, 300], [item], [obs])

        # Assert zero critical defects
        critical_defects = [
            i for i in report["issues"] if i.get("severity") == "critical"
        ]
        self.assertEqual(
            len(critical_defects),
            0,
            f"Found unexpected critical defects: {critical_defects}",
        )
        self.assertFalse(report["hard_failure"])
        self.assertEqual(report["status"], "rules_pass")

    def test_source_nodes_ledger_100_percent_preserved_across_all_roles(self):
        """Ledger must preserve 100% of source nodes across titles, headings, paragraphs, captions, and footnotes."""
        roles_data = [
            (
                "p1-b0-g0",
                "title",
                "Paper Title in English",
                "英语论文标题",
                [40, 40, 500, 70],
            ),
            ("p1-b1-g0", "heading", "1. Introduction", "1. 引言", [40, 80, 300, 100]),
            (
                "p1-b2-g0",
                "paragraph",
                "Body paragraph text.",
                "正文段落文字。",
                [40, 110, 280, 160],
            ),
            (
                "p1-b3-g0",
                "caption",
                "Table 1: Measured constants.",
                "表1：测量常数。",
                [40, 170, 280, 200],
            ),
            (
                "p1-b4-g0",
                "footnote",
                "1. Author email note.",
                "1. 作者邮箱注释。",
                [40, 220, 280, 240],
            ),
        ]

        items = []
        source_nodes = []
        for i, (ident, role, src, tr, bbox) in enumerate(roles_data):
            node = {
                "node_id": f"n-{i}",
                "page": 1,
                "reading_order": i,
                "role": role,
                "original": src,
                "bbox": bbox,
            }
            source_nodes.append(node)
            items.append(
                {
                    "item_id": ident,
                    "page_idx": 0,
                    "source_text": src,
                    "translated_text": tr,
                    "bbox": bbox,
                    "layout_role": role,
                    "source_nodes": [node],
                    "inline_math": [],
                    "quality": {},
                }
            )

        skipped_figure = {
            "page": 1,
            "reason": "figure",
            "text": "",
            "bbox": [300, 110, 500, 200],
            "source_nodes": [
                {
                    "node_id": "n-fig",
                    "page": 1,
                    "reading_order": 5,
                    "role": "figure",
                    "disposition": "preserve",
                    "original": "",
                }
            ],
        }

        # Build ledger
        ledger = build_ledger("test_sha256", [0], {0: items}, [skipped_figure])

        # Verification of 100% node presence
        total_source_lines = len(source_nodes) + 1  # 5 items + 1 figure
        self.assertEqual(
            len(ledger["nodes"]),
            total_source_lines,
            "Source nodes ledger count mismatch",
        )
        self.assertEqual(
            len({n["node_id"] for n in ledger["nodes"]}),
            total_source_lines,
            "Duplicate node IDs detected in ledger",
        )

        # Document quality audit check
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temp:
            source_pdf = Path(temp) / "source.pdf"
            with fitz.open() as doc:
                doc.new_page(width=600, height=800)
                doc.save(str(source_pdf))
            spec = {
                "source": str(source_pdf),
                "source_sha256": "test_sha256",
                "pages": {"0": items},
                "preserved_regions": [skipped_figure],
                "ledger": ledger,
            }
            obs_list = [
                {
                    "paragraph_id": it["item_id"],
                    "content_bbox": it["bbox"],
                    "cover_bbox": it["bbox"],
                    "actual_bbox": it["bbox"],
                    "text": it["translated_text"],
                    "font_size_pt": 9.0 if it["layout_role"] != "footnote" else 7.0,
                    "formula_positions": [],
                }
                for it in items
            ]

            # Mock layer audit
            report = document_quality(spec, {}, {0: obs_list})

            # Ledger status checks: all source nodes preserved without missing_node defects
            self.assertEqual(len(report["ledger"]["nodes"]), total_source_lines)
            missing_nodes = [
                i
                for p in report["pages"]
                for i in p["issues"]
                if i["type"] == "missing_node"
            ]
            self.assertEqual(
                len(missing_nodes),
                0,
                f"Unexpected missing node issues: {missing_nodes}",
            )
            for node in report["ledger"]["nodes"]:
                self.assertIn(
                    node["status"],
                    {"translated", "preserved"},
                    f"Node {node['node_id']} has invalid status {node['status']}",
                )
                self.assertNotEqual(node["status"], "failed")

    def test_invariant_ledger_preserved_during_bounded_repair(self):
        """When bounded_repair modifies paragraphs, the ledger node count and mapping remain 100% intact."""
        item = {
            "item_id": "p1-b0-g0",
            "page_idx": 0,
            "source_text": "Overflowing text.",
            "translated_text": "溢出文本。",
            "bbox": [50, 50, 200, 80],
            "layout_role": "paragraph",
            "source_nodes": [
                {
                    "node_id": "p1-b0-l0",
                    "role": "paragraph",
                    "original": "Overflowing text.",
                }
            ],
        }
        obs = {
            "paragraph_id": item["item_id"],
            "content_bbox": [50, 50, 200, 80],
            "cover_bbox": [50, 50, 200, 80],
            "actual_bbox": [50, 50, 200, 95],
            "text": item["translated_text"],
            "font_size_pt": 9.0,
            "formula_positions": [],
        }

        report = page_quality(1, [0, 0, 300, 300], [item], [obs])
        spec = {
            "pages": {"0": [item]},
            "preserved_regions": [],
            "ledger": {
                "nodes": [
                    {
                        "node_id": "p1-b0-l0",
                        "paragraph_id": item["item_id"],
                        "page": 1,
                        "disposition": "translate",
                        "status": "pending",
                    }
                ]
            },
        }

        revised, changes = bounded_repair({"pages": [report]}, spec, round=1)

        # Ledger nodes must remain exactly 1 and match
        self.assertEqual(len(revised["ledger"]["nodes"]), 1)
        self.assertEqual(revised["ledger"]["nodes"][0]["node_id"], "p1-b0-l0")
        self.assertEqual(revised["ledger"]["nodes"][0]["paragraph_id"], item["item_id"])

    def test_invariant_missing_node_triggers_critical_hard_failure(self):
        """If a source node is omitted or untranslated, document_quality marks it failed and triggers hard failure."""
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temp:
            source_pdf = Path(temp) / "source.pdf"
            with fitz.open() as doc:
                doc.new_page(width=600, height=800)
                doc.save(str(source_pdf))
            item = {
                "item_id": "p1-b0-g0",
                "page_idx": 0,
                "source_text": "Source text.",
                "translated_text": "",  # empty translation
                "bbox": [50, 50, 200, 80],
                "layout_role": "paragraph",
                "source_nodes": [
                    {
                        "node_id": "p1-b0-l0",
                        "role": "paragraph",
                        "original": "Source text.",
                    }
                ],
            }
            spec = {
                "source": str(source_pdf),
                "source_sha256": "test_sha256",
                "pages": {"0": [item]},
                "preserved_regions": [],
                "ledger": {
                    "nodes": [
                        {
                            "node_id": "p1-b0-l0",
                            "paragraph_id": item["item_id"],
                            "page": 1,
                            "disposition": "translate",
                            "original": "Source text.",
                            "bbox": [50, 50, 200, 80],
                        }
                    ]
                },
            }

            report = document_quality(spec, {}, {0: []})

            self.assertTrue(report["hard_failure"])
            self.assertEqual(report["export_status"], "blocked")
            missing_node_issues = [
                i
                for p in report["pages"]
                for i in p["issues"]
                if i["type"] == "missing_node"
            ]
            self.assertEqual(len(missing_node_issues), 1)
            self.assertEqual(missing_node_issues[0]["severity"], "critical")
            self.assertEqual(report["ledger"]["nodes"][0]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
