"""Thread-safe, session-scoped UI progress from real backend events.

No timer advances the percentage: polling only refreshes elapsed time and the
latest callback. A paused/cancelled run retains its last confirmed position.
"""

from __future__ import annotations

import html
import math
import threading
import time

STAGES = {
    "idle": "等待上传",
    "queued": "等待资源",
    "starting": "准备任务",
    "parse": "解析与保护",
    "terms": "提取专业术语",
    "translate": "翻译段落",
    "page_translate": "逐页翻译与排版",
    "render": "排版与生成文档",
    "quality": "程序质检",
    "repair": "有限排版修复",
    "export": "生成下载文件",
    "complete": "处理完成",
    "review_required": "完成 · 待复核",
    "failed": "处理失败",
    "resource_paused": "资源保护暂停",
    "cancelled": "已取消",
    "cancelling": "正在取消",
    "partial": "部分文件完成",
}
TERMINAL = {
    "complete",
    "review_required",
    "failed",
    "resource_paused",
    "cancelled",
    "partial",
}


class TranslationProgress:
    def __init__(self, *, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.RLock()
        self.started = self.clock()
        self.finished = None
        self.updated = self.started
        self.running = True
        self.cancel_requested = False
        self.cancel_event = threading.Event()
        self.data = dict(
            stage="starting",
            fraction=0.0,
            file="",
            file_index=0,
            files=0,
            files_done=0,
            completed=0,
            total=0,
            page=0,
            pages=0,
            pages_completed=0,
            cache_hits=0,
            paragraph_id="",
            translated_completed=0,
            translated_total=0,
            failed_blocks=0,
            completed_failed_blocks=0,
            batch_failed_blocks=0,
            message="准备翻译任务",
        )

    def __call__(self, fraction, desc=None, **_):
        with self.lock:
            # Regressions during model cooling / cache resume must not rewind.
            number = float(fraction)
            if math.isfinite(number):
                self.data["fraction"] = max(
                    self.data["fraction"], min(1.0, max(0.0, number))
                )
            if desc:
                self.data["message"] = str(desc)
            self.updated = self.clock()

    def detail(self, **fields):
        with self.lock:
            if not self.running:
                return
            if fields.get("stage") and fields["stage"] != self.data["stage"]:
                for key in ("completed", "total"):
                    self.data[key] = 0
            for key in self.data:
                if key not in fields or key == "fraction":
                    continue
                if key in {
                    "files",
                    "files_done",
                    "file_index",
                    "completed",
                    "total",
                    "page",
                    "pages",
                    "pages_completed",
                    "cache_hits",
                    "failed_blocks",
                }:
                    self.data[key] = max(0, int(fields[key] or 0))
                else:
                    self.data[key] = str(fields[key] or "")
            if fields.get("stage", self.data["stage"]) == "translate":
                self.data["translated_completed"] = self.data["completed"]
                self.data["translated_total"] = self.data["total"]
            if "failed_blocks" in fields:
                self.data["batch_failed_blocks"] = (
                    self.data["completed_failed_blocks"] + self.data["failed_blocks"]
                )
            self.updated = self.clock()

    def start_batch(self, files):
        self.detail(files=files, stage="starting", message="准备翻译任务")

    def start_file(self, source, index, total):
        with self.lock:
            self.data["completed_failed_blocks"] += self.data["failed_blocks"]
            self.data["batch_failed_blocks"] = self.data["completed_failed_blocks"]
            self.data.update(
                file=str(source),
                file_index=index,
                files=total,
                completed=0,
                total=0,
                page=0,
                pages=0,
                pages_completed=0,
                cache_hits=0,
                paragraph_id="",
            )
            self.data.update(
                translated_completed=0, translated_total=0, failed_blocks=0
            )
        self.detail(stage="parse", message="正在准备论文与解析文字")

    def finish(self, stage, message, *, files_done=None):
        with self.lock:
            self.data.update(stage=stage, message=message)
            if files_done is not None:
                self.data["files_done"] = files_done
            if stage in {"complete", "review_required", "partial"}:
                self.data["fraction"] = 1.0
            self.running = False
            self.finished = self.updated = self.clock()

    def snapshot(self):
        with self.lock:
            return {
                **self.data,
                "running": self.running,
                "elapsed": max(0, (self.finished or self.clock()) - self.started),
                "cancel_requested": self.cancel_requested,
            }


class ProgressRegistry:
    """Only the request's session hash can access a task's progress."""

    def __init__(self):
        self.lock = threading.RLock()
        self.entries = {}

    def begin(self, session):
        if not session:
            raise ValueError("缺少界面会话，请刷新页面后重试")
        with self.lock:
            self._clean()
            old = self.entries.get(session)
            if old and old.running:
                raise ValueError("本窗口已有翻译任务，请等待完成或取消后重试")
            self.entries[session] = TranslationProgress()
            return self.entries[session]

    def get(self, session):
        with self.lock:
            self._clean()
            return self.entries.get(session)

    def _clean(self):
        now = time.monotonic()
        for key, tracker in list(self.entries.items()):
            if not tracker.running and now - tracker.updated > 3600:
                del self.entries[key]


def progress_html(snapshot=None):
    d = snapshot or dict(
        stage="idle",
        fraction=0,
        message="上传论文并选择设置后，点击开始翻译。",
        files_done=0,
        files=0,
        completed=0,
        total=0,
        page=0,
        pages=0,
        pages_completed=0,
        cache_hits=0,
        elapsed=0,
        file="",
        running=False,
    )
    stage = d["stage"]
    label = STAGES.get(stage, stage)
    percent = min(99 if d.get("running") else 100, max(0, int(d["fraction"] * 100)))
    percent_label = f"已处理 {percent}%" if stage == "failed" else f"{percent}%"
    elapsed = int(d.get("elapsed", 0))
    duration = f"{elapsed // 60:02d}:{elapsed % 60:02d}"
    escape = lambda x: html.escape(str(x), quote=True)
    tone = (
        "paused"
        if stage in {"resource_paused", "queued", "cancelling"}
        else (
            "error"
            if stage == "failed"
            else (
                "done"
                if stage in {"complete", "review_required", "partial"}
                else "active" if d.get("running") else "idle"
            )
        )
    )
    counters = [f"论文 {d.get('files_done', 0)} / {d.get('files', 0) or '—'}"]
    if d.get("translated_total"):
        counters.append(
            f"已处理段落 {d['translated_completed']} / {d['translated_total']}"
        )
    if d.get("pages"):
        counters.append(f"完成页 {d.get('pages_completed', 0)} / {d['pages']}")
    if d.get("page"):
        counters.append(f"当前原文第 {d['page']} 页")
    if d.get("cache_hits"):
        counters.append(f"缓存复用 {d['cache_hits']} 段")
    if d.get("batch_failed_blocks"):
        counters.append(
            f"失败段落 当前 {d.get('failed_blocks', 0)}（批次累计 {d['batch_failed_blocks']}）"
        )
    info = " · ".join(counters)
    file = d.get("file", "")
    filename = (
        f"第 {d.get('file_index', 0)} / {d.get('files', 0)} 篇 · {file}"
        if file
        else "尚未开始处理论文"
    )
    return f"""<section class="live-progress {tone}" aria-label="实时翻译进度">
      <div class="progress-heading"><strong>{escape(label)}</strong><span class="progress-percent">{escape(percent_label)}</span></div>
      <div class="translation-track" role="progressbar" aria-label="批次处理进度" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{percent}" aria-valuetext="{escape(label)}，{escape(info)}">
        <div class="translation-fill" style="width:{percent}%"></div>
      </div>
      <div class="progress-file" title="{escape(filename)}">{escape(filename)}</div>
      <div class="progress-metrics"><span>{escape(info)}</span><span>已用时 {duration}</span></div>
      <div class="progress-message">{escape(d.get('message', ''))}</div>
    </section>"""


progress_registry = ProgressRegistry()
