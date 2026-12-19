import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pdf2zh.retain_paths import work_root


class RuntimePathTests(unittest.TestCase):
    def test_explicit_root_overrides_git_worktree(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            with patch.dict(os.environ, {"PDF2ZH_WORK_ROOT": str(root / "assets")}):
                self.assertEqual(work_root(root / "repo"), root / "assets")
                from pdf2zh.retain_backend import cache_root, runtime_paths

                self.assertEqual(runtime_paths()[0], root / "assets/retain-pdf-en")
                with patch.dict(os.environ, {"PDF2ZH_RETAIN_CACHE_ROOT": ""}):
                    self.assertEqual(cache_root(), root / "assets/runtime/retain-cache")

    def test_legacy_explicit_root_remains_supported(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            with patch.dict(
                os.environ,
                {"PDF2ZH_WORK_ROOT": "", "PDF2ZH_RETAIN_WORK_ROOT": str(root)},
            ):
                self.assertEqual(work_root(root / "repo"), root)

    def test_worktree_uses_primary_checkout_runtime(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(
                os.environ, {"PDF2ZH_WORK_ROOT": "", "PDF2ZH_RETAIN_WORK_ROOT": ""}
            ),
        ):
            root = Path(folder).resolve()
            primary = root / "project/work/PDFMathTranslate"
            (primary / "pdf2zh").mkdir(parents=True)
            (primary / "pyproject.toml").touch()
            gitdir = primary / ".git/worktrees/secondary"
            gitdir.mkdir(parents=True)
            (gitdir / "commondir").write_text("../..")
            secondary = root / "checkouts/secondary"
            secondary.mkdir(parents=True)
            (secondary / ".git").write_text("gitdir: " + str(gitdir))
            self.assertEqual(work_root(secondary), primary.parent)

    def test_normal_checkout_and_invalid_metadata_keep_sibling_root(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(
                os.environ, {"PDF2ZH_WORK_ROOT": "", "PDF2ZH_RETAIN_WORK_ROOT": ""}
            ),
        ):
            repo = Path(folder).resolve() / "PDFMathTranslate"
            repo.mkdir()
            self.assertEqual(work_root(repo), repo.parent)
            (repo / ".git").write_text("invalid git metadata")
            self.assertEqual(work_root(repo), repo.parent)
