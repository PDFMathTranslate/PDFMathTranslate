# PDF layout fidelity audit

Run the same offline checks on outputs from either backend. The tool compares
the source PDF with its mono and dual exports. It prints a JSON report and exits
with status 1 when a measured invariant differs.

```sh
python qa/layout_fidelity/audit_pdfs.py \
  --source source.pdf --mono mono.pdf --dual dual.pdf \
  --layout side_by_side --translated-pages 1 3 --checks checks.json
```

Omit `--translated-pages` for whole-document runs. The audit expects
both outputs to retain the full page sequence. For alternating output, use
`--layout alternating`.

`--checks` accepts source-bound protected regions and paired text anchors.
Page numbers start at 1. Rectangles use unrotated PyMuPDF coordinates in points.

```json
{
  "protected_regions": [
    {"page": 1, "name": "figure artwork", "bbox": [40, 110, 280, 270]}
  ],
  "text_anchors": [
    {
      "page": 3, "name": "section heading", "source": "Results", "target": "结果",
      "source_within": [300, 400, 365, 435], "target_within": [298, 380, 560, 460],
      "x_tolerance_pt": 2, "y_tolerance_pt": 2
    }
  ]
}
```

Each anchor must match one searchable fragment in each PDF. Use independent
search rectangles when a translated label can move or occurs multiple times.
The coordinate tolerances measure text boxes, which include font metrics.
Use a region check when exact source ink must survive.

The report records file hashes, page geometry, changed pixel count and bounds,
URI and internal GoTo differences, outline hierarchy and target page numbers,
explicit page labels, and the number of checks run. Pixel checks
use the same PyMuPDF renderer and scale for both PDFs. Even a small
antialiasing difference is reported. Annotations are excluded from raster
comparisons and navigation is checked separately. Protected artwork, tables and
formulas need explicitly authored regions. Translated prose still requires
coverage and semantic review.
