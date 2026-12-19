"""Sequential batch translation helpers for PDF files.

The GUI owns translation configuration and passes a single-file callback. This
module handles per-file isolation, status reporting, cancellation, and archives.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import re
import time
import uuid
import zipfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BatchProgress:
    """A progress event emitted before and after each paper is processed."""

    current_index: int
    total: int
    completed: int
    current_file: Path
    status: str


@dataclass
class BatchItemResult:
    """Result for one source PDF."""

    index: int
    source: Path
    output_dir: Path
    status: str
    mono_pdf: Path | None = None
    dual_pdf: Path | None = None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        value = {
            "index": self.index,
            "source": str(self.source),
            "output_dir": str(self.output_dir),
            "status": self.status,
            "mono_pdf": str(self.mono_pdf) if self.mono_pdf else None,
            "dual_pdf": str(self.dual_pdf) if self.dual_pdf else None,
            "error": self.error,
        }
        report_path = self.output_dir / "retain-report.json"
        if report_path.exists():
            try:
                value["retain_quality"] = json.loads(report_path.read_text())
            except (OSError, ValueError):
                value["quality_report_warning"] = "质量报告无法读取"
        terms_path = self.output_dir / "术语表.json"
        if terms_path.exists():
            try:
                terms = json.loads(terms_path.read_text())
                value["terminology"] = {
                    "count": len(terms.get("terms", [])),
                    "cache_hit": terms.get("cache_hit", False),
                    "timings": terms.get("timings", {}),
                    "warnings": terms.get("warnings", []),
                }
            except (OSError, ValueError):
                pass
        return value


@dataclass
class BatchResult:
    """Files and per-paper statuses produced by one batch run."""

    batch_dir: Path
    items: list[BatchItemResult]
    mono_zip: Path
    dual_zip: Path
    result_json: Path
    cancelled: bool = False

    @property
    def succeeded(self) -> int:
        return sum(item.status == "success" for item in self.items)

    @property
    def failed(self) -> int:
        return sum(item.status == "failed" for item in self.items)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly result suitable for a GUI response."""
        return {
            "batch_dir": str(self.batch_dir),
            "items": [item.as_dict() for item in self.items],
            "mono_zip": str(self.mono_zip),
            "dual_zip": str(self.dual_zip),
            "result_json": str(self.result_json),
            "succeeded": self.succeeded,
            "failed": self.failed,
            "cancelled": self.cancelled,
        }


class BatchCancelled(Exception):
    """Raised after a cancelled batch has been finalized.

    ``result`` contains the completed archives and report, including the
    successful and failed files that finished before cancellation.
    """

    def __init__(self, result: BatchResult):
        self.result = result
        super().__init__("批量翻译已取消")


TranslateOne = Callable[[Path, Path], Any]
ProgressCallback = Callable[[BatchProgress], Any]
CancelEvent = Any

_CANCEL_EXCEPTIONS = (
    asyncio.CancelledError,
    concurrent.futures.CancelledError,
    BatchCancelled,
)


def _safe_stem(source: Path) -> str:
    """Make a short, portable directory name from an input filename."""
    stem = source.stem
    safe = re.sub(r"[^\w.-]+", "_", stem, flags=re.UNICODE).strip("._-")
    return (safe or "paper")[:80]


def _is_cancelled(cancel_event: CancelEvent | None) -> bool:
    if cancel_event is None:
        return False
    is_set = getattr(cancel_event, "is_set", None)
    if callable(is_set):
        return bool(is_set())
    return bool(cancel_event)


def _get_output_paths(result: Any) -> tuple[Path | None, Path | None]:
    if isinstance(result, Mapping):
        mono = result.get("mono", result.get("mono_pdf_path"))
        dual = result.get("dual", result.get("dual_pdf_path"))
    else:
        mono = getattr(result, "mono_pdf_path", getattr(result, "mono", None))
        dual = getattr(result, "dual_pdf_path", getattr(result, "dual", None))

    return (
        Path(mono) if mono is not None else None,
        Path(dual) if dual is not None else None,
    )


def _validate_output(path: Path | None, item_dir: Path) -> Path | None:
    if path is None:
        return None
    path = path.resolve()
    resolved_item_dir = item_dir.resolve()
    if not path.is_relative_to(resolved_item_dir):
        raise ValueError(f"输出文件必须位于本篇论文目录内：{path.name}")
    if not path.is_file():
        raise ValueError(f"翻译回调返回的文件不存在：{path.name}")
    return path


def _make_archives(items: list[BatchItemResult], mono_zip: Path, dual_zip: Path):
    with zipfile.ZipFile(mono_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for item in items:
            if item.status in {"success", "review_required"} and item.mono_pdf:
                archive.write(
                    item.mono_pdf,
                    arcname=f"{item.index:03d}-{_safe_stem(item.source)}/{item.mono_pdf.name}",
                )

    with zipfile.ZipFile(dual_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for item in items:
            if item.status in {"success", "review_required"} and item.dual_pdf:
                archive.write(
                    item.dual_pdf,
                    arcname=f"{item.index:03d}-{_safe_stem(item.source)}/{item.dual_pdf.name}",
                )


def _write_report(
    items: list[BatchItemResult], result_json: Path, cancelled: bool, elapsed_seconds=0
):
    report = {
        "总耗时秒": round(elapsed_seconds, 3),
        "批次状态": (
            "已取消"
            if cancelled
            else (
                "资源保护暂停"
                if any(i.status == "paused" for i in items)
                else (
                    "部分失败"
                    if any(i.status == "failed" for i in items)
                    and any(i.status in {"success", "review_required"} for i in items)
                    else (
                        "处理失败"
                        if any(i.status == "failed" for i in items)
                        else "已完成"
                    )
                )
            )
        ),
        "是否取消": cancelled,
        "总数": len(items),
        "成功数": sum(item.status == "success" for item in items),
        "待复核数": sum(item.status == "review_required" for item in items),
        "暂停数": sum(item.status == "paused" for item in items),
        "失败数": sum(item.status == "failed" for item in items),
        "取消数": sum(item.status == "cancelled" for item in items),
        "论文结果": [
            {
                "序号": item.index,
                "源文件": item.source.name,
                "诊断目录": str(item.output_dir.resolve()),
                "状态": item.status,
                "状态说明": {
                    "success": "成功",
                    "review_required": "已导出待复核版本",
                    "paused": "资源阈值暂停，断点已保留",
                    "failed": "失败",
                    "cancelled": "已取消，未处理",
                }.get(item.status, item.status),
                "单语 PDF": str(item.mono_pdf) if item.mono_pdf else None,
                "双语 PDF": str(item.dual_pdf) if item.dual_pdf else None,
                "错误": item.error,
                "质量与耗时": item.as_dict().get("retain_quality"),
                "术语提取": item.as_dict().get("terminology"),
            }
            for item in items
        ],
    }
    result_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def batch_translate(
    files: Iterable[str | PathLike[str] | Path],
    translate_one: TranslateOne,
    output_root: str | PathLike[str] | Path,
    progress_callback: ProgressCallback | None = None,
    cancel_event: CancelEvent | None = None,
) -> BatchResult:
    """Translate PDFs one by one into isolated directories.

    ``translate_one(source, item_output_dir)`` should return a mapping with
    optional ``mono`` and ``dual`` paths. It may also return an object exposing
    ``mono_pdf_path`` and ``dual_pdf_path``. Returned files must be inside the
    supplied per-paper output directory.

    The progress callback receives :class:`BatchProgress`. Returning exactly
    ``False`` requests cancellation; callbacks such as Gradio's progress helper
    can simply return ``None``. An event with ``is_set()`` is also supported.
    Individual translation exceptions are recorded and the following PDF is
    still attempted. Cancellation finalizes the partial report and archives,
    then raises :class:`BatchCancelled` carrying that result.
    """
    started = time.perf_counter()
    source_files = [Path(file) for file in files]
    batch_dir = Path(output_root) / f"batch-{uuid.uuid4().hex[:12]}"
    batch_dir.mkdir(parents=True, exist_ok=False)

    items: list[BatchItemResult] = []
    total = len(source_files)
    cancelled = False
    next_index = 1

    def emit(index: int, source: Path, status: str) -> bool:
        if progress_callback is None:
            return False
        progress = BatchProgress(
            current_index=index,
            total=total,
            completed=len(items),
            current_file=source,
            status=status,
        )
        try:
            return progress_callback(progress) is False
        except _CANCEL_EXCEPTIONS:
            return True

    for index, source in enumerate(source_files, start=1):
        next_index = index
        item_dir = batch_dir / f"{index:03d}-{_safe_stem(source)}"

        if _is_cancelled(cancel_event) or emit(index, source, "starting"):
            cancelled = True
            items.append(BatchItemResult(index, source, item_dir, "cancelled"))
            next_index = index + 1
            break

        item_dir.mkdir(parents=True, exist_ok=False)
        try:
            translated = translate_one(source, item_dir)
            mono_pdf, dual_pdf = _get_output_paths(translated)
            mono_pdf = _validate_output(mono_pdf, item_dir)
            dual_pdf = _validate_output(dual_pdf, item_dir)
            if mono_pdf is None and dual_pdf is None:
                raise ValueError("翻译回调未返回单语或双语 PDF")
            item = BatchItemResult(
                index,
                source,
                item_dir,
                "success",
                mono_pdf=mono_pdf,
                dual_pdf=dual_pdf,
            )
            from pdf2zh.retain_presentation import read_quality_state

            state = read_quality_state(item_dir)
            if state == "blocked":
                raise ValueError("质检阻止导出，请查看逐页报告。")
            if state == "review_required":
                item.status = "review_required"
            items.append(item)
        except _CANCEL_EXCEPTIONS as error:
            items.append(
                BatchItemResult(
                    index,
                    source,
                    item_dir,
                    "cancelled",
                    error=str(error) or None,
                )
            )
            cancelled = True
            next_index = index + 1
            break
        except Exception as error:  # A failed paper does not stop the batch.
            from pdf2zh.retain_resources import ResourcePauseRequested

            if isinstance(error, ResourcePauseRequested):
                items.append(
                    BatchItemResult(index, source, item_dir, "paused", error=str(error))
                )
                cancelled = True
                next_index = index + 1
                break
            items.append(
                BatchItemResult(
                    index,
                    source,
                    item_dir,
                    "failed",
                    error=f"{type(error).__name__}: {error}",
                )
            )

        stop_after_item = emit(index, source, items[-1].status)

        if stop_after_item or _is_cancelled(cancel_event):
            cancelled = True
            next_index = index + 1
            break

        next_index = index + 1

    if cancelled:
        for index in range(next_index, total + 1):
            source = source_files[index - 1]
            items.append(
                BatchItemResult(
                    index,
                    source,
                    batch_dir / f"{index:03d}-{_safe_stem(source)}",
                    "cancelled",
                )
            )

    mono_zip = batch_dir / "单语译文.zip"
    dual_zip = batch_dir / "双语译文.zip"
    result_json = batch_dir / "批次结果.json"
    _make_archives(items, mono_zip, dual_zip)
    _write_report(items, result_json, cancelled, time.perf_counter() - started)
    result = BatchResult(
        batch_dir=batch_dir,
        items=items,
        mono_zip=mono_zip,
        dual_zip=dual_zip,
        result_json=result_json,
        cancelled=cancelled,
    )
    if cancelled:
        raise BatchCancelled(result)
    return result
