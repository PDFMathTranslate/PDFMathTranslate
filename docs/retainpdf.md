# Experimental RetainPDF backend

RetainPDF extracts native PDF text, uses a PDFMathTranslate translation service,
and renders the translated paragraphs with Typst. Enable it in the web UI for
text-based PDFs. Use the standard backend with OCR for image-only documents.

## Set up the renderer on macOS or Linux

Start in the PDFMathTranslate source checkout. Have Python 3.11, Git, `uv`, and
Typst 0.15.1 available on `PATH`. Choose a writable directory for the renderer
and its isolated Python environment.

```sh
export PDF2ZH_RETAIN_WORK_ROOT="$PWD/../retainpdf-runtime"
mkdir -p "$PDF2ZH_RETAIN_WORK_ROOT/retain-runtime/bin"
git clone https://github.com/newnol/retain-pdf-en.git "$PDF2ZH_RETAIN_WORK_ROOT/retain-pdf-en"
git -C "$PDF2ZH_RETAIN_WORK_ROOT/retain-pdf-en" checkout --detach eacf62beca74e9f195890484352d34c04eca74c2
git -C "$PDF2ZH_RETAIN_WORK_ROOT/retain-pdf-en" apply --unidiff-zero "$PWD/script/retainpdf-renderer.patch"
uv venv --python 3.11 "$PDF2ZH_RETAIN_WORK_ROOT/retain-runtime/.venv"
uv pip install --python "$PDF2ZH_RETAIN_WORK_ROOT/retain-runtime/.venv/bin/python" \
  'Pillow==10.4.0' 'PyMuPDF==1.26.5' 'pikepdf==10.13.0.post1' \
  'requests==2.32.5' 'urllib3==2.5.0'
ln -s "$(command -v typst)" "$PDF2ZH_RETAIN_WORK_ROOT/retain-runtime/bin/typst"
uv run pdf2zh -i
```

In the web UI, select **RetainPDF** as the backend. Choose a translation
service and either side-by-side or alternating bilingual export. Keep the
runtime directory outside version control. The renderer patch is distributed
with the [RetainPDF MIT license](../script/retainpdf-renderer.LICENSE).

Set `PDF2ZH_RETAIN_CACHE_ROOT` to override the cache location. To enable cooling
and early release for a dedicated loopback Ollama server, set
`PDF2ZH_RETAIN_MANAGED_OLLAMA_HOST` to the same endpoint configured in the
translation settings. Set `PDF2ZH_RETAIN_OLLAMA_PID_FILE` to include that local
Ollama process tree in resource measurements.

The [offline layout audit](../qa/layout_fidelity/README.md) can compare mono
and bilingual exports with a source PDF you provide. Layout checks cover
geometry, navigation and explicitly selected regions. Review translated prose
for completeness and meaning.
