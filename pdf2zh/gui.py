import asyncio
import cgi
import os
import shutil
import socket
import uuid
from asyncio import CancelledError
from pathlib import Path
import typing as T

import gradio as gr
import requests
import tqdm
from gradio_pdf import PDF
from string import Template
import logging

from pdf2zh import __version__
from pdf2zh.high_level import translate
from pdf2zh.doclayout import ModelInstance
from pdf2zh.config import ConfigManager
from pdf2zh.ui_progress import progress_registry, progress_html
from pdf2zh.translator import (
    AnythingLLMTranslator,
    AzureOpenAITranslator,
    AzureTranslator,
    BaseTranslator,
    BingTranslator,
    DeepLTranslator,
    DeepLXTranslator,
    DifyTranslator,
    ArgosTranslator,
    GeminiTranslator,
    GoogleTranslator,
    MiniMaxTranslator,
    ModelScopeTranslator,
    OllamaTranslator,
    OpenAITranslator,
    SiliconTranslator,
    TencentTranslator,
    XinferenceTranslator,
    ZhipuTranslator,
    GrokTranslator,
    GroqTranslator,
    DeepseekTranslator,
    OpenAIlikedTranslator,
    QwenMtTranslator,
    X302AITranslator,
)
from babeldoc.docvision.doclayout import OnnxModel
from babeldoc import __version__ as babeldoc_version

logger = logging.getLogger(__name__)


def translation_output_root():
    """Resolve the batch writer and restored quality panel from one location."""
    return Path.cwd() / "outputs" / "翻译结果"


class _LazyModel:
    """Defers model loading until first access so the GUI starts instantly."""

    def __init__(self):
        self._model = None

    def _ensure_loaded(self):
        if self._model is None:
            self._model = OnnxModel.load_available()

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        self._ensure_loaded()
        return getattr(self._model, name)


BABELDOC_MODEL = _LazyModel()
# The following variables associate strings with translators
service_map: dict[str, BaseTranslator] = {
    "Google": GoogleTranslator,
    "Bing": BingTranslator,
    "DeepL": DeepLTranslator,
    "DeepLX": DeepLXTranslator,
    "Ollama": OllamaTranslator,
    "Xinference": XinferenceTranslator,
    "AzureOpenAI": AzureOpenAITranslator,
    "OpenAI": OpenAITranslator,
    "Zhipu": ZhipuTranslator,
    "ModelScope": ModelScopeTranslator,
    "Silicon": SiliconTranslator,
    "Gemini": GeminiTranslator,
    "Azure": AzureTranslator,
    "Tencent": TencentTranslator,
    "Dify": DifyTranslator,
    "AnythingLLM": AnythingLLMTranslator,
    "Argos Translate": ArgosTranslator,
    "Grok": GrokTranslator,
    "Groq": GroqTranslator,
    "DeepSeek": DeepseekTranslator,
    "MiniMax": MiniMaxTranslator,
    "OpenAI-liked": OpenAIlikedTranslator,
    "Ali Qwen-Translation": QwenMtTranslator,
    "302.AI": X302AITranslator,
}

# The following variables associate strings with specific languages
lang_map = {
    "Simplified Chinese": "zh",
    "Traditional Chinese": "zh-TW",
    "English": "en",
    "French": "fr",
    "German": "de",
    "Japanese": "ja",
    "Korean": "ko",
    "Russian": "ru",
    "Spanish": "es",
    "Italian": "it",
}

# The following variable associate strings with page ranges
page_map = {
    "All": None,
    "First": [0],
    "First 5 pages": list(range(0, 5)),
    "Others": None,
}

# Check if this is a public demo, which has resource limits
flag_demo = False

# Limit resources
if ConfigManager.get("PDF2ZH_DEMO"):
    flag_demo = True
    service_map = {
        "Google": GoogleTranslator,
    }
    page_map = {
        "First": [0],
        "First 20 pages": list(range(0, 20)),
    }
    client_key = ConfigManager.get("PDF2ZH_CLIENT_KEY")
    server_key = ConfigManager.get("PDF2ZH_SERVER_KEY")


# Limit Enabled Services
enabled_services: T.Optional[T.List[str]] = ConfigManager.get("ENABLED_SERVICES")
if isinstance(enabled_services, list):
    default_services = ["Google", "Bing"]
    enabled_services_names = [str(_).lower().strip() for _ in enabled_services]
    enabled_services = [
        k
        for k in service_map.keys()
        if str(k).lower().strip() in enabled_services_names
    ]
    if len(enabled_services) == 0:
        raise RuntimeError("No services available.")
    enabled_services = default_services + enabled_services
else:
    enabled_services = list(service_map.keys())


# Configure about Gradio show keys
hidden_gradio_details: bool = bool(ConfigManager.get("HIDDEN_GRADIO_DETAILS"))


# Public demo control
def verify_recaptcha(response):
    """
    This function verifies the reCAPTCHA response.
    """
    recaptcha_url = "https://www.google.com/recaptcha/api/siteverify"
    data = {"secret": server_key, "response": response}
    result = requests.post(recaptcha_url, data=data).json()
    return result.get("success")


def download_with_limit(url: str, save_path: str, size_limit: int) -> str:
    """
    This function downloads a file from a URL and saves it to a specified path.

    Inputs:
        - url: The URL to download the file from
        - save_path: The path to save the file to
        - size_limit: The maximum size of the file to download

    Returns:
        - The path of the downloaded file
    """
    chunk_size = 1024
    total_size = 0
    with requests.get(url, stream=True, timeout=10) as response:
        response.raise_for_status()
        content = response.headers.get("Content-Disposition")
        try:  # filename from header
            _, params = cgi.parse_header(content)
            filename = params["filename"]
        except Exception:  # filename from url
            filename = os.path.basename(url)
        filename = os.path.splitext(os.path.basename(filename))[0] + ".pdf"
        with open(save_path / filename, "wb") as file:
            for chunk in response.iter_content(chunk_size=chunk_size):
                total_size += len(chunk)
                if size_limit and total_size > size_limit:
                    raise gr.Error("文件超过大小限制")
                file.write(chunk)
    return save_path / filename


def stop_translate_file(state: dict) -> None:
    """
    This function stops the translation process.

    Inputs:
        - state: The state of the translation process

    Returns:- None
    """
    session_id = state["session_id"]
    if session_id is None:
        return
    if session_id in cancellation_event_map:
        logger.info(f"Stopping translation for session {session_id}")
        cancellation_event_map[session_id].set()


def import_translations_to_zotero(
    variant, translated_items, review_confirmed=False, progress=gr.Progress()
):
    from pdf2zh.zotero import ZoteroError, import_translations_to_zotero as import_files

    try:
        result = import_files(
            translated_items,
            variant,
            progress=progress,
            review_confirmed=review_confirmed,
        )
    except ZoteroError as exc:
        raise gr.Error(str(exc)) from exc

    label = "单语译文（Mono）" if variant == "mono" else "双语对照（Dual）"
    lines = [
        f"### Zotero 导入完成：{len(result['imported'])} / {len(result['imported']) + len(result['failed'])} 篇（{label}）"
    ]
    if result["imported"]:
        lines.append("已导入为我的文库中的独立 PDF 附件。")
    if result["failed"]:
        lines.extend(f"- {source}：{message}" for source, message in result["failed"])
    return gr.update(value="\n\n".join(lines), visible=True)


def term_library_preview(domains, custom_file=None, query=""):
    from pdf2zh.term_library import resolve_library, normalized, DOMAINS

    try:
        library = resolve_library(domains, custom_file)
    except (ValueError, OSError) as exc:
        raise gr.Error(str(exc)) from exc
    key = normalized(query or "")
    origins = {
        "project-curated": "项目维护",
        "user": "自定义导入",
        "ECDICT": "词典候选",
    }
    rows = [
        [
            t.source,
            t.target,
            DOMAINS.get(t.domain, t.domain),
            "待核对" if t.status == "candidate" else "采用",
            origins.get(t.origin, t.origin),
        ]
        for t in library.entries
        if not key
        or key in normalized(t.source + " " + t.target + " " + " ".join(t.aliases))
    ]
    active = sum(t.status != "candidate" for t in library.entries)
    return (
        f"当前词库：{active} 条可采用，{len(library.entries)-active} 条候选。仅用于英语 → 简体中文；候选需编辑确认后采用。",
        rows,
    )


def export_term_library(domains, custom_file=None):
    import tempfile
    import json
    from pdf2zh.term_library import resolve_library

    try:
        library = resolve_library(domains, custom_file)
    except (ValueError, OSError) as exc:
        raise gr.Error(str(exc)) from exc
    with tempfile.NamedTemporaryFile(
        prefix="专业术语库-", suffix=".json", mode="w", encoding="utf-8", delete=False
    ) as stream:
        json.dump(
            {
                "source_language": "en",
                "target_language": "zh-Hans",
                "entries": [t.record() for t in library.entries],
            },
            stream,
            ensure_ascii=False,
            indent=2,
        )
        return stream.name


def translate_file(
    file_type,
    file_input,
    link_input,
    service,
    lang_from,
    lang_to,
    page_range,
    page_input,
    prompt,
    threads,
    skip_subset_fonts,
    ignore_cache,
    vfont,
    mode_choice,
    dual_layout,
    auto_terms,
    recaptcha_response,
    state,
    env0,
    env1,
    env2,
    env3,
    env4,
    env5,
    progress=gr.Progress(),
    cancel_event=None,
    glossary_domains=None,
    glossary_file=None,
):
    from threading import Event
    from pdf2zh.batch import batch_translate, BatchCancelled
    from pdf2zh.kernel.legacy import LegacyKernel
    from pdf2zh.kernel.protocol import TranslateRequest
    from pdf2zh.local_backends import translate_babeldoc
    from pdf2zh.retain_backend import translate_retain, LayoutPrefetch
    from pdf2zh.term_library import resolve_library

    try:
        term_library = resolve_library(glossary_domains, glossary_file)
    except (ValueError, OSError) as exc:
        raise gr.Error(str(exc)) from exc

    if flag_demo and not verify_recaptcha(recaptcha_response):
        raise gr.Error("验证码验证失败")
    files = (
        list(file_input or [])
        if isinstance(file_input, (list, tuple))
        else ([file_input] if file_input else [])
    )
    if file_type == "Link":
        if not link_input:
            raise gr.Error("请填写 PDF 链接")
        download_dir = Path("work/runtime/downloads") / uuid.uuid4().hex
        download_dir.mkdir(parents=True)
        files = [
            download_with_limit(
                link_input, download_dir, 5 * 1024 * 1024 if flag_demo else None
            )
        ]
    if not files:
        raise gr.Error("请至少上传一篇 PDF 论文")
    if hasattr(progress, "start_batch"):
        progress.start_batch(len(files))
    try:
        threads = int(threads)
        if not 1 <= threads <= 16:
            raise ValueError()
    except (ValueError, TypeError):
        raise gr.Error("并发翻译数请输入 1 至 16 的整数")
    selected_pages = page_map[page_range]
    if page_range == "Others":
        try:
            selected_pages = []
            for part in page_input.replace("，", ",").split(","):
                limits = [int(x.strip()) for x in part.split("-")]
                if not limits or min(limits) < 1 or len(limits) > 2:
                    raise ValueError()
                first, last = limits[0], limits[-1]
                if first > last:
                    raise ValueError()
                selected_pages.extend(range(first - 1, last))
            selected_pages = sorted(set(selected_pages))
        except (ValueError, TypeError):
            raise gr.Error("页码格式不正确，请使用 1-3,5 这样的格式")

    if mode_choice == "fast":
        from pdf2zh.doclayout import ModelInstance, OnnxModel

        if ModelInstance.value is None:
            ModelInstance.value = OnnxModel.load_available()
    translator = service_map[service]
    values = [env0, env1, env2, env3, env4, env5]
    settings = {}
    for i, (key, default) in enumerate(translator.envs.items()):
        value = values[i] if i < len(values) else None
        if value in (None, "", "***"):
            value = ConfigManager.get_env_by_translatername(translator, key, default)
        settings[key] = value
    session_id = uuid.uuid4()
    state["session_id"] = session_id
    cancel = cancel_event if cancel_event is not None else Event()
    cancellation_event_map[session_id] = cancel
    completed = 0
    total = len(files)
    glossary_results = []
    prefetch = (
        LayoutPrefetch(files, selected_pages, cancel)
        if mode_choice == "retain" and not ignore_cache
        else None
    )

    def one_file(source, output_dir):
        from pdf2zh.terminology import (
            extract_terms,
            glossary_prompt,
            approved_terms,
            sample_pdf,
        )
        from pdf2zh.retain_quality import atomic_json

        sample, coverage = sample_pdf(source, selected_pages)
        library_report = term_library.report(
            sample, lang_map[lang_from], lang_map[lang_to]
        )
        library_report["coverage"] = coverage
        atomic_json(Path(output_dir) / "采用的术语库.json", library_report)
        glossary = {
            "document": f"{completed+1:03d}-{source.name}",
            "terms": [
                {"source": t["source"], "target": t["target"]}
                for t in library_report["terms"]
            ],
            "warnings": [],
            "library": library_report,
        }
        effective_prompt = prompt
        if hasattr(progress, "detail"):
            progress.detail(stage="parse", message="正在解析文字、识别段落与保护公式")
        prepared = prefetch.consume(source) if prefetch is not None else None
        if auto_terms:
            if hasattr(progress, "detail"):
                progress.detail(
                    stage="terms", message="正在提取专业术语；候选译法仍需人工核对"
                )
            progress(
                completed / total,
                desc=f"正在提取第 {completed + 1}/{total} 篇专业术语：{source.name}",
            )
            local_settings = (
                settings
                if translator is OllamaTranslator
                else {
                    key: ConfigManager.get_env_by_translatername(
                        OllamaTranslator, key, default
                    )
                    for key, default in OllamaTranslator.envs.items()
                }
            )
            try:
                glossary = extract_terms(
                    source,
                    output_dir,
                    host=local_settings["OLLAMA_HOST"],
                    model=local_settings["OLLAMA_MODEL"],
                    lang_in=lang_from,
                    lang_out=lang_to,
                    pages=selected_pages,
                    cancel_event=cancel,
                    term_library=term_library,
                )
            except Exception as exc:
                glossary = {
                    "document": source.name,
                    "terms": [],
                    "warnings": [f"术语提取失败，已继续翻译：{exc}"],
                }
            by_source = {t["source"].casefold(): t for t in glossary["terms"]}
            by_source.update(
                {
                    t["source"].casefold(): {
                        "source": t["source"],
                        "target": t["target"],
                    }
                    for t in library_report["terms"]
                }
            )
            glossary["terms"] = list(by_source.values())
            glossary["library"] = library_report
            glossary["document"] = f"{completed + 1:03d}-{source.name}"
            if mode_choice == "retain":
                # Retain protects the built-in lexicon with checked tokens.
                # An extra JSON glossary can confuse small translation models
                # and would change the checkpoint key just by enabling the table.
                effective_prompt = prompt
            elif translator.CustomPrompt:
                effective_prompt = glossary_prompt(
                    prompt, approved_terms(glossary["terms"], term_library=term_library)
                )
            elif glossary["terms"]:
                glossary["warnings"].append(
                    "当前服务不支持额外提示词；仅采用所选词库的保护替换，模型候选供核对。"
                )
        glossary_results.append(glossary)

        def update(fraction):
            progress(
                (completed + fraction) / total,
                **(
                    {}
                    if hasattr(progress, "detail")
                    else {
                        "desc": f"正在处理第 {completed + 1}/{total} 篇：{source.name}"
                    }
                ),
            )

        if hasattr(progress, "detail"):
            update.detail = progress.detail
            progress.detail(
                stage="translate", message="正在翻译；页面和段落计数随后端回调更新"
            )
        if mode_choice in {"babeldoc", "retain"}:
            adapter = (
                translate_babeldoc if mode_choice == "babeldoc" else translate_retain
            )
            extra = (
                {"vfont": vfont}
                if mode_choice == "babeldoc"
                else {"prepared_document": prepared}
            )
            translated = adapter(
                source,
                output_dir,
                translator,
                envs=settings,
                lang_in=lang_map[lang_from],
                lang_out=lang_map[lang_to],
                pages=selected_pages,
                prompt=effective_prompt,
                threads=threads,
                ignore_cache=ignore_cache,
                dual_layout=dual_layout,
                cancel_event=cancel,
                progress=update,
                term_library=term_library,
                **extra,
            )
            if hasattr(progress, "detail"):
                progress.detail(
                    stage="export", message="整理译文与报告；批次结束后生成下载文件"
                )
            update(1.0)
            return translated
        if mode_choice != "fast":
            raise ValueError("未知翻译后端")
        request = TranslateRequest(
            files=[str(source)],
            output=str(output_dir),
            pages=selected_pages,
            lang_in=lang_map[lang_from],
            lang_out=lang_map[lang_to],
            service=translator.name,
            thread=threads,
            envs=settings,
            prompt=effective_prompt or None,
            skip_subset_fonts=skip_subset_fonts,
            ignore_cache=ignore_cache,
            vfont=vfont,
            term_library=term_library,
        )
        fast_pages = [0]

        def fast_update(bar):
            fast_pages[0] = bar.total or 0
            # The legacy callback fires BEFORE the current page is processed.
            # Only the preceding pages can be counted as completed.
            done = max(0, bar.n - 1)
            page = (
                selected_pages[done] + 1
                if selected_pages and done < len(selected_pages)
                else bar.n
            )
            if hasattr(progress, "detail"):
                progress.detail(
                    stage="page_translate",
                    page=page,
                    pages=bar.total,
                    pages_completed=done,
                    message="正在逐页翻译与排版",
                )
            update(0.05 + 0.85 * done / bar.total if bar.total else 0)

        result = LegacyKernel().translate(
            request, callback=fast_update, cancellation_event=cancel
        )[0]
        if hasattr(progress, "detail"):
            progress.detail(
                stage="export",
                pages=fast_pages[0],
                pages_completed=fast_pages[0],
                message="整理译文与报告；批次结束后生成下载文件",
            )
        update(1)
        return {"mono": result.mono_pdf, "dual": result.dual_pdf}

    def batch_progress(event):
        nonlocal completed
        completed = event.completed
        if hasattr(progress, "start_file") and event.status == "starting":
            progress.start_file(
                event.current_file.name, event.current_index, event.total
            )
        if hasattr(progress, "detail"):
            progress.detail(files_done=event.completed)
            if event.status == "failed":
                progress.detail(
                    stage="failed",
                    message="本篇处理失败，诊断已保存；继续处理剩余论文。",
                )
        progress(
            completed / total,
            **(
                {}
                if hasattr(progress, "detail")
                else {"desc": f"已处理 {completed}/{total} 篇"}
            ),
        )

    try:
        try:
            result = batch_translate(
                files,
                one_file,
                translation_output_root(),
                progress_callback=batch_progress,
                cancel_event=cancel,
            )
        except BatchCancelled as exc:
            result = exc.result
        direct_delivery = mode_choice == "retain"
        if direct_delivery:
            import json

            try:
                batch_report_data = json.loads(result.result_json.read_text())
                for row in batch_report_data.get("论文结果", []):
                    row["交付模式"] = "direct"
                result.result_json.write_text(
                    json.dumps(batch_report_data, ensure_ascii=False, indent=2)
                )
            except (OSError, ValueError, TypeError):
                pass
        successes = [
            item
            for item in result.items
            if item.status in {"success", "review_required"}
        ]
        failed = sum(item.status == "failed" for item in result.items)
        paused = sum(item.status == "paused" for item in result.items)
        title = (
            "资源保护暂停"
            if paused
            else (
                "翻译已取消"
                if result.cancelled
                else (
                    "部分处理失败"
                    if failed and successes
                    else "处理失败" if failed else "翻译完成"
                )
            )
        )
        status = f"### {title}：完成导出 {len(successes)} 篇，失败 {failed} 篇"
        if paused:
            status += f"\n\n{paused} 篇因资源保护暂停，断点与已校验缓存已保留；保持缓存开启可恢复。"
        if mode_choice == "retain" and successes:
            status += "\n\nPDF 已生成，可直接下载。"
        if mode_choice == "retain" and successes:
            import json

            reports = []
            for item in successes:
                try:
                    reports.append(
                        json.loads((item.output_dir / "retain-report.json").read_text())
                    )
                except (OSError, ValueError, TypeError):
                    continue
            translated = sum(int(r.get("translated_blocks", 0) or 0) for r in reports)
            if translated:
                status += f"\n\n已完成 {translated} 个文本段落的翻译。"
        if failed:
            status += "\n\n" + "\n".join(
                f"- {item.source.name}：{item.error}"
                for item in result.items
                if item.status == "failed"
            )
        if result.cancelled:
            status += "\n\n已保留完成的译文；未完成论文可重新上传。"
        if len(files) == 1 and successes:
            mono, dual = str(successes[0].mono_pdf), str(successes[0].dual_pdf)
        else:
            mono = str(result.mono_zip) if successes and result.mono_zip else None
            dual = str(result.dual_zip) if successes and result.dual_zip else None
        glossary_files, glossary_rows = [], []
        if glossary_results:
            from pdf2zh.terminology import export_glossaries

            glossary_files, glossary_rows = export_glossaries(
                glossary_results, result.batch_dir
            )
            status += f"\n\n词库匹配与候选共 {len(glossary_rows)} 条（按论文抽样统计）；每篇附词库来源清单。"
            for glossary in glossary_results:
                for warning in glossary.get("warnings", []):
                    status += f"\n- {glossary['document']}：{warning}"
        preview_path = str(successes[0].mono_pdf) if successes else None
        zotero_items = [
            {
                "source": item.source.name,
                "mono": str(item.mono_pdf) if item.mono_pdf else None,
                "dual": str(item.dual_pdf) if item.dual_pdf else None,
                **({"delivery_mode": "direct"} if direct_delivery else {}),
            }
            for item in successes
        ]
        # A failed report is inspectable, but its blocked PDF is never importable.
        zotero_items.extend(
            {
                "source": item.source.name,
                "mono": None,
                "dual": None,
                "diagnostic_dir": str(item.output_dir),
                "status": item.status,
                "error": item.error,
                "batch_report": str(result.result_json),
                **({"delivery_mode": "direct"} if direct_delivery else {}),
            }
            for item in result.items
            if item.status in {"failed", "paused", "cancelled"}
        )
        from pdf2zh.retain_supervision import failure_summary

        diagnostics = failure_summary(zotero_items) if failed else ""
        available_variants = []
        if any(item["mono"] for item in zotero_items):
            available_variants.append(("单语译文（Mono）", "mono"))
        if any(item["dual"] for item in zotero_items):
            available_variants.append(("双语对照（Dual）", "dual"))
        default_variant = (
            "mono" if any(item["mono"] for item in zotero_items) else "dual"
        )
        if hasattr(progress, "finish"):
            stage = (
                "resource_paused"
                if paused
                else (
                    "cancelled"
                    if result.cancelled
                    else (
                        "partial"
                        if failed and successes
                        else (
                            "failed"
                            if failed
                            else (
                                "review_required"
                                if any(i.status == "review_required" for i in successes)
                                else "complete"
                            )
                        )
                    )
                )
            )
            progress.finish(
                stage,
                f"导出 {len(successes)} 篇 · 失败 {failed} 篇"
                + (
                    "；断点已保存，开启缓存后重试同一论文可恢复。"
                    if paused
                    else (
                        "；任务已取消，已完成结果与缓存已保留。"
                        if result.cancelled
                        else (
                            "；" + (diagnostics or "请查看处理报告与错误信息") + "。"
                            if failed
                            else "；PDF 已生成，可直接下载。"
                        )
                    )
                ),
                files_done=len(successes) + failed,
            )
        return (
            gr.update(value=mono, visible=bool(mono)),
            preview_path,
            gr.update(value=dual, visible=bool(dual)),
            gr.update(value=status, visible=True),
            gr.update(value=str(result.result_json), visible=True),
            gr.update(value=glossary_rows, visible=bool(glossary_rows)),
            gr.update(value=glossary_files or None, visible=bool(glossary_files)),
            zotero_items,
            gr.update(
                choices=available_variants,
                value=default_variant,
                visible=bool(available_variants),
            ),
            gr.update(visible=bool(available_variants)),
            gr.update(value="", visible=False),
        )
    finally:
        if prefetch is not None:
            prefetch.close()
        cancellation_event_map.pop(session_id, None)


def begin_live_progress(request: gr.Request):
    try:
        tracker = progress_registry.begin(request.session_hash)
    except ValueError as exc:
        raise gr.Error(str(exc))
    return (
        progress_html(tracker.snapshot()),
        gr.update(interactive=False),
        gr.update(interactive=True),
    )


def poll_live_progress(request: gr.Request, state=None):
    tracker = progress_registry.get(request.session_hash)
    translating = tracker is not None and tracker.running
    # Candidate generation and future visual review share the existing cancel
    # event map; their cancel control must also remain usable.
    reviewing = (state or {}).get("session_id") in cancellation_event_map
    running = translating or reviewing
    return (
        progress_html(tracker.snapshot() if tracker else None),
        gr.update(interactive=not running),
        gr.update(
            interactive=running and not (translating and tracker.cancel_requested)
        ),
    )


def translate_file_live(
    file_type,
    file_input,
    link_input,
    service,
    lang_from,
    lang_to,
    page_range,
    page_input,
    prompt,
    threads,
    skip_subset_fonts,
    ignore_cache,
    vfont,
    mode_choice,
    dual_layout,
    auto_terms,
    recaptcha_response,
    state,
    env0,
    env1,
    env2,
    env3,
    env4,
    env5,
    request: gr.Request,
    progress=gr.Progress(),
    glossary_domains=None,
    glossary_file=None,
):
    tracker = progress_registry.get(request.session_hash)
    if tracker is None or not tracker.running:
        tracker = progress_registry.begin(request.session_hash)
    try:
        if tracker.cancel_requested:
            tracker.finish("cancelled", "任务已取消")
            raise gr.Error("任务已取消")
        return translate_file(
            file_type,
            file_input,
            link_input,
            service,
            lang_from,
            lang_to,
            page_range,
            page_input,
            prompt,
            threads,
            skip_subset_fonts,
            ignore_cache,
            vfont,
            mode_choice,
            dual_layout,
            auto_terms,
            recaptcha_response,
            state,
            env0,
            env1,
            env2,
            env3,
            env4,
            env5,
            progress=tracker,
            cancel_event=tracker.cancel_event,
            glossary_domains=glossary_domains,
            glossary_file=glossary_file,
        )
    except BaseException as exc:
        if tracker.running:
            from pdf2zh.retain_resources import ResourcePauseRequested

            stage = (
                "resource_paused"
                if isinstance(exc, ResourcePauseRequested)
                else "cancelled" if tracker.cancel_requested else "failed"
            )
            tracker.finish(
                stage, str(exc) or "任务已停止，已保留完成的结果与诊断材料。"
            )
        raise


def cancel_live_translation(state, request: gr.Request):
    tracker = progress_registry.get(request.session_hash)
    if tracker and tracker.running:
        tracker.cancel_requested = True
        tracker.cancel_event.set()
        tracker.detail(
            stage="cancelling", message="正在取消，已完成的译文与缓存会保留。"
        )
    stop_translate_file(state)


def load_quality_panel(items):
    from pdf2zh.retain_supervision import inspect_outputs

    text, files, choices = inspect_outputs(items)
    return (
        text,
        gr.update(value=files or None, visible=bool(files)),
        gr.update(choices=choices, value=None),
    )


def refresh_quality_panel(items, inspect_legacy=True):
    from pdf2zh.retain_presentation import (
        current_result_items,
        result_downloads,
        result_report,
        import_available,
    )

    items = current_result_items(items)
    from pdf2zh.retain_presentation import _declares_direct_export

    has_direct = False
    for item in items:
        anchor = item.get("diagnostic_dir") or item.get("mono") or item.get("dual")
        if anchor:
            directory = (
                Path(anchor).resolve()
                if item.get("diagnostic_dir")
                else Path(anchor).resolve().parent
            )
            if item.get("delivery_mode") == "direct" or _declares_direct_export(
                directory
            ):
                has_direct = True
                break
    if has_direct:
        direct_files = any(i.get("mono") or i.get("dual") for i in items)
        direct_errors = [
            i.get("error")
            for i in items
            if i.get("delivery_mode") == "direct" and i.get("error")
        ]
        summary = (
            "PDF 已生成，可直接下载。"
            if direct_files
            else "直接导出失败。"
            + (" " + str(direct_errors[0]) if direct_errors else "")
        )
        files = gr.update(value=None, visible=False)
        choices = gr.update(choices=[], value=None)
    elif inspect_legacy:
        summary, files, choices = load_quality_panel(items)
    else:
        summary = "没有可下载的 PDF。"
        files = gr.update(value=None, visible=False)
        choices = gr.update(choices=[], value=None)
    downloads = result_downloads(items)
    variants = [
        (label, kind)
        for label, kind in [("单语译文（Mono）", "mono"), ("双语对照（Dual）", "dual")]
        if downloads[kind]
    ]
    review = any(
        i.get("quality_state") == "review_required"
        for i in items
        if i.get("mono") or i.get("dual")
    )
    available = [i for i in items if i.get("mono") or i.get("dual")]
    preview = next((i["mono"] for i in available if i.get("mono")), None)
    report = result_report(items)
    title = f"### 当前译文：可下载 {len(available)} 篇"
    blocked = sum(i.get("quality_state") == "blocked" for i in items)
    if blocked and not has_direct:
        title += f"，质检阻止 {blocked} 篇"
    failed = sum(
        i.get("status") == "failed" and i.get("quality_state") != "blocked"
        for i in items
    )
    if failed:
        title += f"，处理失败 {failed} 篇"
    if has_direct:
        direct_failed = sum(
            i.get("delivery_mode") == "direct" and i.get("status") == "failed"
            for i in items
        )
        if direct_failed:
            title += f"，直接导出失败 {direct_failed} 篇"
    paused = sum(i.get("status") == "paused" for i in items)
    if paused:
        title += f"，资源暂停 {paused} 篇"
    panel_summary = gr.update(value=summary, visible=False) if has_direct else summary
    return (
        panel_summary,
        files,
        choices,
        items,
        gr.update(value=downloads["mono"], visible=bool(downloads["mono"])),
        preview,
        gr.update(value=downloads["dual"], visible=bool(downloads["dual"])),
        gr.update(
            choices=variants,
            value=variants[0][1] if variants else None,
            visible=bool(variants),
        ),
        gr.update(visible=bool(variants), interactive=import_available(items)),
        gr.update(value=False, visible=review),
        None,
        "",
        gr.update(interactive=False),
        gr.update(interactive=False),
        gr.update(interactive=False),
        gr.update(value=title, visible=bool(items)),
        gr.update(value="", visible=False),
        gr.update(value=report, visible=bool(report)),
    )


def restore_result_panel():
    from pdf2zh.retain_supervision import latest_quality_items

    return refresh_quality_panel(
        latest_quality_items(translation_output_root()), inspect_legacy=False
    )


def reset_candidate_panel(choice):
    return (
        None,
        "",
        gr.update(interactive=bool(choice)),
        gr.update(interactive=False),
        gr.update(interactive=False),
    )


def import_button_state(items, review_confirmed):
    from pdf2zh.retain_presentation import import_available

    return gr.update(interactive=import_available(items, review_confirmed))


def restore_latest_quality_panel():
    from pdf2zh.retain_supervision import inspect_outputs, latest_quality_items

    output_root = translation_output_root()
    items = latest_quality_items(output_root)
    text, files, choices = inspect_outputs(items)
    if not items:
        text = "没有找到包含逐页质量报告的已完成批次。"
    return (
        text,
        gr.update(value=files or None, visible=bool(files)),
        gr.update(choices=choices, value=None),
        items,
    )


def visual_release_accepted():
    import json

    path = Path(__file__).resolve().parents[2] / "vision-runtime/acceptance.json"
    try:
        gate = json.loads(path.read_text())
        basic = (
            gate.get("visual_release_accepted") is True
            and gate.get("cycles_completed", 0) >= 10
            and gate.get("valid_smoke_passed") is True
            and gate.get("full_batch_passed") is True
            and gate.get("budget_compatibility_passed") is True
            and bool(gate.get("acceptance_conditions"))
            and all(v is True for v in gate["acceptance_conditions"].values())
        )
        if not basic:
            return False
        import hashlib

        files = gate.get("pipeline_code_files", {})
        if not files:
            return False
        root = Path(__file__).resolve().parents[3]
        return all(
            (root / name).exists()
            and hashlib.sha256((root / name).read_bytes()).hexdigest() == sha
            for name, sha in files.items()
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def visual_review_panel(items, state):
    if not visual_release_accepted():
        raise gr.Error(
            "视觉兼容与资源验收尚未完成；保持待复核状态，诊断运行可用独立测试命令。"
        )
    from pdf2zh.retain_supervision import review_outputs
    from threading import Event

    session_id = uuid.uuid4()
    state["session_id"] = session_id
    cancel = Event()
    cancellation_event_map[session_id] = cancel
    try:
        summaries = review_outputs(items, cancel_event=cancel)
        text, files, choices = load_quality_panel(items)
        return text + "\n\n" + str(summaries), files, choices
    finally:
        cancellation_event_map.pop(session_id, None)


def candidate_panel(choice, items, service, prompt, state, *values):
    from pdf2zh.retain_supervision import semantic_candidate, candidate_review_text

    translator = service_map[service]
    settings = {}
    for i, (key, default) in enumerate(translator.envs.items()):
        settings[key] = (
            values[i]
            if i < len(values) and values[i] not in (None, "", "***")
            else ConfigManager.get_env_by_translatername(translator, key, default)
        )
    from threading import Event

    session_id = uuid.uuid4()
    state["session_id"] = session_id
    cancel = Event()
    cancellation_event_map[session_id] = cancel
    try:
        candidate = semantic_candidate(
            choice,
            items,
            translator_class=translator,
            envs=settings,
            prompt=prompt,
            cancel_event=cancel,
        )
        return candidate_review_text(candidate), candidate["id"]
    finally:
        cancellation_event_map.pop(session_id, None)


def resolve_candidate_panel(choice, items, identifier, accept):
    from pdf2zh.retain_supervision import resolve_candidate

    result = resolve_candidate(choice, items, identifier, accept=accept)
    return result["message"], *refresh_quality_panel(items)


# Global setup
custom_blue = gr.themes.Color(
    c50="#E8F3FF",
    c100="#BEDAFF",
    c200="#94BFFF",
    c300="#6AA1FF",
    c400="#4080FF",
    c500="#165DFF",  # Primary color
    c600="#0E42D2",
    c700="#0A2BA6",
    c800="#061D79",
    c900="#03114D",
    c950="#020B33",
)

custom_css = """
    .gradio-container {max-width: 1480px !important; margin: auto;}
    .secondary-text {color: var(--body-text-color-subdued) !important;}
    footer {visibility: hidden}
    .env-warning {color: #dd5500 !important;}
    .env-success {color: #559900 !important;}

    /* Add dashed border to input-file class */
    .input-file {
        border: 1.2px dashed #165DFF !important;
        border-radius: 6px !important;
    }

    .progress-bar-wrap {
        border-radius: 8px !important;
    }

    .progress-bar {
        border-radius: 8px !important;
    }

    .pdf-canvas canvas {
        width: 100%;
    }
    #translation-workspace {gap: 24px; align-items: flex-start;}
    .workspace-sidebar, .workspace-main {gap: 16px !important; min-width: 0;}
    .workspace-main > .tabs {width: 100%;}
    .aligned-actions {gap: 12px !important; align-items: stretch !important;}
    .aligned-actions button {min-height: 44px; margin: 0 !important;}
    .candidate-select-row {align-items: flex-end !important; gap: 12px !important;}
    .candidate-select-row button {min-height: 44px; margin-bottom: 0 !important;}
    .live-progress {border: 1px solid var(--border-color-primary); border-radius: 12px;
        padding: 18px 20px; background: var(--block-background-fill);}
    #live-translation-progress {padding: 0 !important; border: 0 !important;}
    #live-translation-progress .html-container {padding: 0 !important;}
    .progress-heading {display: flex; align-items: center; justify-content: space-between;
        gap: 16px; color: var(--body-text-color); margin-bottom: 12px; font-size: 16px;}
    .progress-percent {font-size: 22px; font-weight: 650; font-variant-numeric: tabular-nums;}
    .translation-track {height: 10px; background: var(--background-fill-secondary);
        border-radius: 8px; overflow: hidden; border: 1px solid var(--border-color-primary);}
    .translation-fill {height: 100%; background: #165dff; border-radius: 8px;
        transition: width .3s ease;}
    .live-progress.paused .translation-fill {background: #b7791f;}
    .live-progress.error .translation-fill {background: #c53030;}
    .live-progress.done .translation-fill {background: #25855a;}
    .progress-file {margin-top: 12px; overflow: hidden; text-overflow: ellipsis;
        white-space: nowrap; color: var(--body-text-color); font-weight: 500;}
    .progress-metrics {display: flex; flex-wrap: wrap; justify-content: space-between;
        gap: 8px; margin-top: 6px; color: var(--body-text-color-subdued);
        font-size: 13px; font-variant-numeric: tabular-nums;}
    .progress-message {margin-top: 9px; color: var(--body-text-color); opacity: .78;
        font-size: 13px; overflow-wrap: anywhere;}
    @media (max-width: 900px) {
        #translation-workspace {flex-direction: column; gap: 16px;}
        #translation-workspace > .workspace-sidebar,
        #translation-workspace > .workspace-main {width: 100%; flex-basis: auto !important;}
    }
    @media (prefers-reduced-motion: reduce) {.translation-fill {transition: none;}}
    """

demo_recaptcha = """
    <script src="https://www.google.com/recaptcha/api.js?render=explicit" async defer></script>
    <script type="text/javascript">
        var onVerify = function(token) {
            el=document.getElementById('verify').getElementsByTagName('textarea')[0];
            el.value=token;
            el.dispatchEvent(new Event('input'));
        };
    </script>
    """

tech_details_string = f"""
                    <summary>项目信息</summary>
                    - GitHub: <a href="https://github.com/Byaidu/PDFMathTranslate">Byaidu/PDFMathTranslate</a><br>
                    - BabelDOC: <a href="https://github.com/funstory-ai/BabelDOC">funstory-ai/BabelDOC</a><br>
                    - 界面作者： <a href="https://github.com/reycn">Rongxin</a><br>
                    - pdf2zh 版本： {__version__} <br>
                    - BabelDOC 版本： {babeldoc_version}
                """
cancellation_event_map = {}

# Gradio 6 takes these styling options in launch() rather than gr.Blocks()
launch_style_kwargs = {
    "theme": gr.themes.Default(
        primary_hue=custom_blue, spacing_size="md", radius_size="lg"
    ),
    "css": custom_css,
    "head": demo_recaptcha if flag_demo else "",
}


# The following code creates the GUI
with gr.Blocks(
    title="PDFMathTranslate - PDF Translation with preserved formats",
) as demo:
    gr.Markdown(
        "# [PDFMathTranslate @ GitHub](https://github.com/Byaidu/PDFMathTranslate)"
    )

    with gr.Row(elem_id="translation-workspace"):
        with gr.Column(scale=1, min_width=320, elem_classes=["workspace-sidebar"]):
            gr.Markdown("## 文件 | 小于 5 MB" if flag_demo else "## 文件")
            gr.Markdown("可一次上传多篇论文，按顺序翻译并打包下载。")
            file_type = gr.Radio(
                choices=[("上传文件", "File"), ("文件链接", "Link")],
                label="输入方式",
                value="File",
            )
            file_input = gr.File(
                label="上传论文（可一次选择多篇 PDF）",
                file_count="multiple",
                file_types=[".pdf"],
                type="filepath",
                elem_classes=["input-file"],
            )
            link_input = gr.Textbox(
                label="链接",
                visible=False,
                interactive=True,
            )
            gr.Markdown("## 翻译设置")
            service = gr.Dropdown(
                label="翻译服务",
                choices=[
                    ("本地大模型（Ollama）" if k == "Ollama" else k, k)
                    for k in enabled_services
                ],
                value=ConfigManager.get("PDF2ZH_DEFAULT_SERVICE", enabled_services[0]),
            )
            envs = []
            for i in range(max(len(t.envs) for t in service_map.values())):
                envs.append(
                    gr.Textbox(
                        visible=False,
                        interactive=True,
                    )
                )
            with gr.Row():
                lang_from = gr.Dropdown(
                    label="源语言",
                    choices=[
                        ("简体中文", "Simplified Chinese"),
                        ("繁体中文", "Traditional Chinese"),
                        ("英语", "English"),
                        ("法语", "French"),
                        ("德语", "German"),
                        ("日语", "Japanese"),
                        ("韩语", "Korean"),
                        ("俄语", "Russian"),
                        ("西班牙语", "Spanish"),
                        ("意大利语", "Italian"),
                    ],
                    value=ConfigManager.get("PDF2ZH_LANG_FROM", "English"),
                )
                lang_to = gr.Dropdown(
                    label="目标语言",
                    choices=[
                        ("简体中文", "Simplified Chinese"),
                        ("繁体中文", "Traditional Chinese"),
                        ("英语", "English"),
                        ("法语", "French"),
                        ("德语", "German"),
                        ("日语", "Japanese"),
                        ("韩语", "Korean"),
                        ("俄语", "Russian"),
                        ("西班牙语", "Spanish"),
                        ("意大利语", "Italian"),
                    ],
                    value=ConfigManager.get("PDF2ZH_LANG_TO", "Simplified Chinese"),
                )
            page_range = gr.Radio(
                choices=[
                    (
                        {
                            "All": "全部页",
                            "First": "第 1 页",
                            "First 5 pages": "前 5 页",
                            "First 20 pages": "前 20 页",
                            "Others": "自定义页码",
                        }.get(k, k),
                        k,
                    )
                    for k in page_map
                ],
                label="翻译页数",
                value=list(page_map.keys())[0],
            )

            page_input = gr.Textbox(
                label="页码范围（例如 1-3,5）",
                visible=False,
                interactive=True,
            )

            mode_choice = gr.Dropdown(
                label="排版翻译后端",
                choices=[
                    ("BabelDOC（增强排版）", "babeldoc"),
                    ("PDFMathTranslate（标准排版）", "fast"),
                    ("RetainPDF（本地解析 · 实验性）", "retain"),
                ],
                value=ConfigManager.get("PDF2ZH_BACKEND", "babeldoc"),
                interactive=True,
            )
            dual_layout = gr.Dropdown(
                label="双语排版（BabelDOC / RetainPDF）",
                choices=[
                    ("左右对照", "side_by_side"),
                    ("原文译文交替页", "alternating"),
                ],
                value="side_by_side",
            )
            gr.Markdown(
                "多篇论文会依次翻译；完成后可下载译文 ZIP、双语 ZIP 和处理报告。"
            )
            gr.Markdown(
                "RetainPDF 本地版保留图表、公式和作者资料，检查译文结构并支持断点复用；适用于文字 PDF，扫描件需先 OCR。"
            )
            auto_terms = gr.Checkbox(
                label="额外提取术语候选（本地模型）",
                value=ConfigManager.get("PDF2ZH_AUTO_TERMS", True),
            )
            gr.Markdown(
                "内置术语用于翻译，模型生成的候选译法供人工核对；完成后可查看及下载术语表。长文抽样最多 12 页、约 1.2 万字符，每篇最多 30 条；建议人工核对。"
            )
            from pdf2zh.term_library import DOMAINS, DEFAULT_DOMAINS

            with gr.Accordion("专业术语库（本地）", open=False):
                glossary_domains = gr.CheckboxGroup(
                    choices=[(label, key) for key, label in DOMAINS.items()],
                    value=list(DEFAULT_DOMAINS),
                    label="采用的领域",
                )
                glossary_file = gr.File(
                    label="导入术语库（JSON / CSV / TSV）",
                    file_types=[".json", ".csv", ".tsv"],
                    type="filepath",
                )
                glossary_query = gr.Textbox(
                    label="查询原文或中文术语",
                    placeholder="例如 molecular docking / 分子对接",
                )
                term_summary, term_rows = term_library_preview(list(DEFAULT_DOMAINS))
                glossary_summary = gr.Markdown(term_summary)
                library_table = gr.Dataframe(
                    headers=["原文", "采用译法", "领域", "状态", "来源"],
                    value=term_rows,
                    interactive=False,
                    label="本次词库",
                    max_height=300,
                )
                library_export_btn = gr.Button("导出当前词库")
                library_export = gr.File(label="下载可编辑词库", interactive=False)
                for control in (glossary_domains, glossary_file, glossary_query):
                    control.change(
                        term_library_preview,
                        inputs=[glossary_domains, glossary_file, glossary_query],
                        outputs=[glossary_summary, library_table],
                        api_name=False,
                    )
                library_export_btn.click(
                    export_term_library,
                    inputs=[glossary_domains, glossary_file],
                    outputs=[library_export],
                    api_name=False,
                )
            with gr.Accordion("更多设置", open=False):
                gr.Markdown("#### 高级选项")
                gr.Markdown(
                    "资源用量仅记录到诊断日志；系统内存压力或交换内存增长不会自动排队或暂停任务。"
                )
                threads = gr.Textbox(
                    label="并发翻译数",
                    interactive=True,
                    value=str(ConfigManager.get("PDF2ZH_THREADS", 1)),
                )
                skip_subset_fonts = gr.Checkbox(
                    label="跳过字体子集化（标准后端）",
                    interactive=True,
                    value=False,
                    visible=False,
                )
                ignore_cache = gr.Checkbox(
                    label="忽略翻译缓存", interactive=True, value=False
                )
                vfont = gr.Textbox(
                    label="公式字体匹配规则（可选）",
                    interactive=True,
                    value=ConfigManager.get("PDF2ZH_VFONT", ""),
                )
                prompt = gr.Textbox(
                    label="自定义翻译提示词", interactive=True, visible=False
                )
                envs.append(prompt)
            mode_choice.change(
                lambda mode: (
                    gr.update(visible=mode in {"babeldoc", "retain"}),
                    gr.update(visible=mode == "fast"),
                ),
                inputs=mode_choice,
                outputs=[dual_layout, skip_subset_fonts],
            )

            def on_select_service(service, evt: gr.EventData):
                translator = service_map[service]
                _envs = []
                for i in range(len(envs)):
                    _envs.append(gr.update(visible=False, value=""))
                for i, env in enumerate(translator.envs.items()):
                    label = env[0]
                    value = ConfigManager.get_env_by_translatername(
                        translator, env[0], env[1]
                    )
                    visible = True
                    if hidden_gradio_details:
                        if (
                            "MODEL" not in str(label).upper()
                            and value
                            and hidden_gradio_details
                        ):
                            visible = False
                        # Hidden Keys From Gradio
                        if "API_KEY" in label.upper():
                            value = "***"  # We use "***" Present Real API_KEY
                    _envs[i] = gr.update(
                        visible=visible,
                        label={
                            "OLLAMA_HOST": "本地模型服务地址",
                            "OLLAMA_MODEL": "本地模型名称",
                        }.get(label, label),
                        value=value,
                    )
                _envs[-1] = gr.update(visible=translator.CustomPrompt)
                return _envs

            demo.load(on_select_service, inputs=service, outputs=envs)

            def on_select_filetype(file_type):
                return (
                    gr.update(visible=file_type == "File"),
                    gr.update(visible=file_type == "Link"),
                )

            def on_select_page(choice):
                if choice == "Others":
                    return gr.update(visible=True)
                else:
                    return gr.update(visible=False)

            def on_vfont_change(value):
                ConfigManager.set("PDF2ZH_VFONT", value)
                return value

            recaptcha_response = gr.Textbox(
                label="验证码响应", elem_id="verify", visible=False
            )
            recaptcha_box = gr.HTML('<div id="recaptcha-box"></div>')
            with gr.Accordion("项目信息", open=False):
                gr.Markdown(tech_details_string, elem_classes=["secondary-text"])
            page_range.select(on_select_page, page_range, page_input)
            service.select(
                on_select_service,
                service,
                envs,
            )
            vfont.change(on_vfont_change, inputs=vfont, outputs=None)
            file_type.select(
                on_select_filetype,
                file_type,
                [file_input, link_input],
                js=(
                    f"""
                    (a,b)=>{{
                        try{{
                            grecaptcha.render('recaptcha-box',{{
                                'sitekey':'{client_key}',
                                'callback':'onVerify'
                            }});
                        }}catch(error){{}}
                        return [a];
                    }}
                    """
                    if flag_demo
                    else ""
                ),
            )

        with gr.Column(scale=2, min_width=450, elem_classes=["workspace-main"]):
            gr.Markdown("## 翻译工作区")
            with gr.Row(elem_classes=["aligned-actions"]):
                translate_btn = gr.Button(
                    "开始翻译", variant="primary", scale=3, min_width=160
                )
                cancellation_btn = gr.Button(
                    "取消翻译",
                    variant="secondary",
                    interactive=False,
                    scale=1,
                    min_width=120,
                )
            live_progress = gr.HTML(
                progress_html(), elem_id="live-translation-progress"
            )
            progress_timer = gr.Timer(0.75)
            with gr.Tabs():
                with gr.Tab("文档预览"):
                    preview = PDF(label="文档预览", visible=True, height=720)
                with gr.Tab("结果与术语"):
                    gr.Markdown(
                        "翻译结束后在此下载 Mono / Dual、批次报告与术语表。Zotero 导入由你选择版本后手动执行。"
                    )
                    output_title = gr.Markdown("## 翻译结果", visible=False)
                    output_file_mono = gr.File(
                        label="下载译文（单篇 PDF / 批量 ZIP）", visible=False
                    )
                    output_file_dual = gr.File(
                        label="下载双语对照（单篇 PDF / 批量 ZIP）", visible=False
                    )
                    batch_report = gr.File(label="下载批次处理报告", visible=False)
                    restore_quality_button = gr.Button(
                        "恢复最近翻译结果", min_width=180
                    )
                    glossary_table = gr.Dataframe(
                        headers=["论文", "原文术语", "建议译法"],
                        datatype=["str", "str", "str"],
                        label="自动提取的专业术语",
                        interactive=False,
                        visible=False,
                    )
                    glossary_download = gr.File(
                        label="下载专业术语表（CSV / JSON）",
                        file_count="multiple",
                        visible=False,
                    )
                    zotero_items_state = gr.State([])
                    zotero_variant = gr.Radio(
                        label="导入 Zotero 的译文版本",
                        choices=[
                            ("单语译文（Mono）", "mono"),
                            ("双语对照（Dual）", "dual"),
                        ],
                        value="mono",
                        interactive=True,
                        visible=False,
                    )
                    zotero_import_button = gr.Button(
                        "导入所选译文到 Zotero", visible=False
                    )
                    zotero_review_confirmed = gr.Checkbox(
                        label="我已对照原文核对待复核译文", value=False, visible=False
                    )
                    zotero_import_status = gr.Markdown(visible=False)
                    gr.Markdown(
                        "导入会将所选 PDF 保存为 Zotero“我的文库”中的独立附件。首次使用时，请在 Zotero 授权弹窗中选择“始终允许”。",
                        visible=True,
                    )
                with gr.Tab("质检与候选确认", visible=False):
                    quality_summary = gr.Markdown(
                        "完成 RetainPDF 翻译后显示逐页报告。规则通过不代表语义正确。资源数据会写入诊断日志，不会触发自动暂停。"
                    )
                    with gr.Row():
                        quality_download = gr.File(
                            label="质量与诊断报告",
                            file_count="multiple",
                            visible=False,
                            scale=4,
                        )
                    visual_button = gr.Button(
                        "审查可疑区域与固定抽样页（资源验收后开放）",
                        interactive=visual_release_accepted(),
                    )
                    gr.Markdown(
                        "视觉模型只提供复核意见；预算不足或用户取消时保存断点，保持待复核状态。扫描件 OCR 与单模型替换不在此流程。"
                    )
                    with gr.Row(elem_classes=["candidate-select-row"]):
                        candidate_choice = gr.Dropdown(
                            label="语义疑点段落",
                            choices=[],
                            interactive=True,
                            scale=3,
                            min_width=240,
                        )
                        candidate_generate = gr.Button(
                            "生成重译候选", interactive=False, scale=1, min_width=150
                        )
                    candidate_details = gr.Textbox(
                        label="原文、原译、候选与证据", lines=9, interactive=False
                    )
                    candidate_id = gr.State(None)
                    with gr.Row(elem_classes=["aligned-actions"]):
                        candidate_accept = gr.Button(
                            "接受候选并重新排版检查",
                            interactive=False,
                            scale=3,
                            min_width=220,
                        )
                        candidate_reject = gr.Button(
                            "拒绝候选", interactive=False, scale=1, min_width=120
                        )
                    candidate_status = gr.Markdown()

    # Event handlers
    file_input.upload(
        lambda x: x[0] if x else None,
        inputs=file_input,
        outputs=preview,
        js=(
            f"""
            (a,b)=>{{
                try{{
                    grecaptcha.render('recaptcha-box',{{
                        'sitekey':'{client_key}',
                        'callback':'onVerify'
                    }});
                }}catch(error){{}}
                return [a];
            }}
            """
            if flag_demo
            else ""
        ),
    )

    state = gr.State({"session_id": None})

    synchronized_outputs = [
        quality_summary,
        quality_download,
        candidate_choice,
        zotero_items_state,
        output_file_mono,
        preview,
        output_file_dual,
        zotero_variant,
        zotero_import_button,
        zotero_review_confirmed,
        candidate_id,
        candidate_details,
        candidate_accept,
        candidate_reject,
        candidate_generate,
        output_title,
        zotero_import_status,
        batch_report,
    ]
    translate_btn.click(
        begin_live_progress,
        inputs=None,
        outputs=[live_progress, translate_btn, cancellation_btn],
        queue=False,
        show_progress="hidden",
        api_name=False,
    ).success(
        lambda: (*refresh_quality_panel([], inspect_legacy=False), ""),
        outputs=[*synchronized_outputs, candidate_status],
        show_progress="hidden",
        api_name=False,
    ).success(
        translate_file_live,
        inputs=[
            file_type,
            file_input,
            link_input,
            service,
            lang_from,
            lang_to,
            page_range,
            page_input,
            prompt,
            threads,
            skip_subset_fonts,
            ignore_cache,
            vfont,
            mode_choice,
            dual_layout,
            auto_terms,
            recaptcha_response,
            state,
            *envs[:-1],
            glossary_domains,
            glossary_file,
        ],
        outputs=[
            output_file_mono,
            preview,
            output_file_dual,
            output_title,
            batch_report,
            glossary_table,
            glossary_download,
            zotero_items_state,
            zotero_variant,
            zotero_import_button,
            zotero_import_status,
        ],
        show_progress="hidden",
    ).then(
        lambda items: refresh_quality_panel(items, inspect_legacy=False),
        inputs=zotero_items_state,
        outputs=synchronized_outputs,
    ).then(
        lambda: None, js="()=>{grecaptcha.reset()}" if flag_demo else ""
    )
    progress_timer.tick(
        poll_live_progress,
        inputs=state,
        outputs=[live_progress, translate_btn, cancellation_btn],
        queue=False,
        show_progress="hidden",
        api_name=False,
    )
    candidate_choice.change(
        reset_candidate_panel,
        inputs=candidate_choice,
        outputs=[
            candidate_id,
            candidate_details,
            candidate_generate,
            candidate_accept,
            candidate_reject,
        ],
        queue=False,
    )
    candidate_id.change(
        lambda identifier: (
            gr.update(interactive=bool(identifier)),
            gr.update(interactive=bool(identifier)),
        ),
        inputs=candidate_id,
        outputs=[candidate_accept, candidate_reject],
        queue=False,
    )
    visual_button.click(
        visual_review_panel,
        inputs=[zotero_items_state, state],
        outputs=[quality_summary, quality_download, candidate_choice],
    ).then(
        refresh_quality_panel, inputs=zotero_items_state, outputs=synchronized_outputs
    )
    restore_quality_button.click(restore_result_panel, outputs=synchronized_outputs)
    candidate_generate.click(
        candidate_panel,
        inputs=[
            candidate_choice,
            zotero_items_state,
            service,
            prompt,
            state,
            *envs[:-1],
        ],
        outputs=[candidate_details, candidate_id],
    )
    candidate_accept.click(
        lambda choice, items, identifier: resolve_candidate_panel(
            choice, items, identifier, True
        ),
        inputs=[candidate_choice, zotero_items_state, candidate_id],
        outputs=[candidate_status, *synchronized_outputs],
    )
    candidate_reject.click(
        lambda choice, items, identifier: resolve_candidate_panel(
            choice, items, identifier, False
        ),
        inputs=[candidate_choice, zotero_items_state, candidate_id],
        outputs=[candidate_status, *synchronized_outputs],
    )
    zotero_review_confirmed.change(
        import_button_state,
        inputs=[zotero_items_state, zotero_review_confirmed],
        outputs=zotero_import_button,
        queue=False,
    )

    zotero_import_button.click(
        import_translations_to_zotero,
        inputs=[zotero_variant, zotero_items_state, zotero_review_confirmed],
        outputs=[zotero_import_status],
    )

    cancellation_btn.click(
        cancel_live_translation,
        inputs=[state],
        queue=False,
    )


def parse_user_passwd(file_path: str) -> tuple:
    """
    Parse the user name and password from the file.

    Inputs:
        - file_path: The file path to read.
    Outputs:
        - tuple_list: The list of tuples of user name and password.
        - content: The content of the file
    """
    tuple_list = []
    content = ""
    if not file_path:
        return tuple_list, content
    if len(file_path) == 2:
        try:
            with open(file_path[1], "r", encoding="utf-8") as file:
                content = file.read()
        except FileNotFoundError:
            print(f"Error: File '{file_path[1]}' not found.")
    try:
        with open(file_path[0], "r", encoding="utf-8") as file:
            tuple_list = [
                tuple(line.strip().split(",")) for line in file if line.strip()
            ]
    except FileNotFoundError:
        print(f"Error: File '{file_path[0]}' not found.")
    return tuple_list, content


def _has_ipv6() -> bool:
    """Check whether the system can bind an IPv6 socket."""
    try:
        sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        sock.close()
        return True
    except OSError:
        return False


def setup_gui(
    share: bool = False, auth_file: list = ["", ""], server_port=7860
) -> None:
    """
    Setup the GUI with the given parameters.

    Inputs:
        - share: Whether to share the GUI.
        - auth_file: The file path to read the user name and password.

    Outputs:
        - None
    """
    user_list, html = parse_user_passwd(auth_file)

    auth_kwargs = {}
    if len(user_list) > 0:
        auth_kwargs = {"auth": user_list, "auth_message": html}

    if flag_demo:
        demo.launch(
            server_name="0.0.0.0",
            max_file_size="5mb",
            inbrowser=True,
            **launch_style_kwargs,
        )
        return

    # Try binding addresses in order: "::" accepts both IPv4+IPv6 on most
    # dual-stack systems, "0.0.0.0" is IPv4-only, "127.0.0.1" is loopback,
    # and finally fall back to Gradio's share mode.
    bind_addresses = []
    if _has_ipv6():
        bind_addresses.append("[::]")
    bind_addresses.append("0.0.0.0")
    bind_addresses.append("127.0.0.1")

    for addr in bind_addresses:
        try:
            demo.launch(
                server_name=addr,
                debug=True,
                inbrowser=True,
                share=share,
                server_port=server_port,
                **auth_kwargs,
                **launch_style_kwargs,
            )
            return
        except Exception:
            print(
                f"Error launching GUI using {addr}.\n"
                "This may be caused by global mode of proxy software."
            )

    # Last resort: let Gradio create a share link
    demo.launch(
        debug=True,
        inbrowser=True,
        share=True,
        server_port=server_port,
        **auth_kwargs,
        **launch_style_kwargs,
    )


# For auto-reloading while developing
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    setup_gui()
