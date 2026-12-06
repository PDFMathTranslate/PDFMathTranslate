"""Resolve shared local runtime assets consistently across Git worktrees."""

import os
from pathlib import Path
from urllib.parse import urlsplit


def work_root(repo_root=None):
    configured = os.environ.get("PDF2ZH_WORK_ROOT") or os.environ.get(
        "PDF2ZH_RETAIN_WORK_ROOT"
    )
    if configured:
        return Path(configured).expanduser().resolve()
    repo = (
        Path(repo_root).resolve()
        if repo_root is not None
        else Path(__file__).resolve().parents[1]
    )
    git_file = repo / ".git"
    if git_file.is_file():
        try:
            entry = git_file.read_text().strip()
            if entry.startswith("gitdir: "):
                git_dir = (repo / entry[len("gitdir: ") :]).resolve()
                common = (
                    git_dir / (git_dir / "commondir").read_text().strip()
                ).resolve()
                primary = common.parent
                if (
                    common.name == ".git"
                    and (primary / "pyproject.toml").is_file()
                    and (primary / "pdf2zh").is_dir()
                ):
                    return primary.parent
        except (OSError, RuntimeError, ValueError):
            pass
    return repo.parent


def acceptance_code_path(name, repo_root):
    """Resolve frozen manifest names against active source and shared assets."""
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("Invalid acceptance code path")
    if relative.parts[:2] == ("work", "PDFMathTranslate"):
        root, parts = Path(repo_root).resolve(), relative.parts[2:]
    elif relative.parts[0] == "work":
        root, parts = work_root(), relative.parts[1:]
    else:
        root, parts = work_root().parent, relative.parts
    path = root.joinpath(*parts).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Acceptance code path escapes its root")
    return path


def managed_ollama_host(envs):
    """Opt in to unloading and cooling a dedicated local Ollama instance."""
    configured = os.environ.get("PDF2ZH_RETAIN_MANAGED_OLLAMA_HOST", "").rstrip("/")
    host = (envs.get("OLLAMA_HOST") or os.environ.get("OLLAMA_HOST") or "").rstrip("/")
    if not configured or configured != host:
        return None
    try:
        address = urlsplit(host)
        if (
            address.scheme in ("http", "https")
            and address.hostname in ("127.0.0.1", "localhost", "::1")
            and not address.username
            and not address.path
            and not address.query
            and not address.fragment
        ):
            return host
    except ValueError:
        pass
    return None


def read_model_process_id():
    """Read an optional PID file supplied by the process owner."""
    configured = os.environ.get("PDF2ZH_RETAIN_OLLAMA_PID_FILE")
    if configured:
        try:
            pid = int(Path(configured).expanduser().read_text())
            if pid > 0:
                return pid
        except (OSError, ValueError):
            pass
    return None
