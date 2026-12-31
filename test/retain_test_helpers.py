from pathlib import Path


def fake_renderer_paths(root: Path) -> tuple[Path, Path, Path]:
    """Satisfy renderer discovery in tests that mock execution."""
    checkout = root / "renderer"
    python = root / "venv" / "python"
    typst = root / "bin" / "typst"
    for path in (
        checkout / "backend/scripts/runtime/pipeline/render_stage.py",
        python,
        typst,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return checkout, python, typst
