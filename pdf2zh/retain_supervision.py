"""Explicit review and human acceptance workflow for completed local batches."""

from copy import deepcopy
from pathlib import Path
import json
import re
import uuid
from threading import Event
from pdf2zh.retain_quality import atomic_json, digest, translate_checked
from pdf2zh.retain_audit import choose_visual_pages, LABELS
from pdf2zh.retain_presentation import issue_label, quality_state


def save_quality(out, report):
    """Keep page reports synchronized after reviews, repairs, or confirmation."""
    out = Path(out)
    from pdf2zh.retain_audit import complete_issue_record

    for page in report["pages"]:
        for problem in page["issues"]:
            complete_issue_record(problem, page["page"])
    atomic_json(out / "quality-report.json", report)
    for page in report["pages"]:
        atomic_json(
            out / "page-quality" / f"page-{page['page']:04d}" / "quality-report.json",
            page,
        )


def mark_review_files(out, zotero_items, spec):
    out = Path(out).resolve()
    for entry in zotero_items:
        for kind in ("mono", "dual"):
            path = Path(entry[kind]) if entry.get(kind) else None
            if path and path.resolve().parent == out:
                if "待复核" not in path.name:
                    marked = path.with_name(path.stem + ".待复核.pdf")
                    path.replace(marked)
                    entry[kind] = str(marked)
                spec[kind] = entry[kind]
    atomic_json(out / "retain-spec.json", spec)


def output_directories(zotero_items):
    from pdf2zh.retain_presentation import _declares_direct_export

    return sorted(
        {
            Path(i["mono"]).resolve().parent
            for i in zotero_items or []
            if i.get("mono")
            and (Path(i["mono"]).parent / "quality-report.json").exists()
            and not _declares_direct_export(Path(i["mono"]).resolve().parent)
        }
    )


def diagnostic_directories(items):
    """Inspect failed reports without making blocked PDFs eligible for actions."""
    directories = set(output_directories(items))
    for item in items or []:
        if item.get("diagnostic_dir"):
            path = Path(item["diagnostic_dir"]).resolve()
            from pdf2zh.retain_presentation import _declares_direct_export

            if (
                item.get("delivery_mode") != "direct"
                and (path / "quality-report.json").is_file()
                and not _declares_direct_export(path)
            ):
                directories.add(path)
    return sorted(directories)


def latest_quality_items(output_root="outputs/翻译结果"):
    """Rebuild the latest completed batch state after a long UI connection drops."""
    root = Path(output_root).resolve()
    if not root.is_dir():
        return []
    reports = sorted(
        root.glob("batch-*/批次结果.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for report_path in reports:
        batch_dir = report_path.parent.resolve()
        try:
            data = json.loads(report_path.read_text())
        except (OSError, ValueError):
            continue
        restored = []
        for index, row in enumerate(data.get("论文结果", []), 1):
            details = row.get("质量与耗时") or {}

            def inside_batch(value):
                if not value:
                    return None
                path = Path(value)
                path = (
                    path if path.is_absolute() else root.parent.parent / path
                ).resolve()
                try:
                    path.relative_to(batch_dir)
                except ValueError:
                    return None
                return path

            mono = inside_batch(row.get("单语 PDF"))
            dual = inside_batch(row.get("双语 PDF"))
            from pdf2zh.retain_presentation import _declares_direct_export

            direct_directory = inside_batch(row.get("诊断目录"))
            if direct_directory is None:
                from pdf2zh.batch import _safe_stem

                direct_directory = (
                    batch_dir
                    / f"{index:03d}-{_safe_stem(Path(row.get('源文件') or 'paper.pdf'))}"
                )
            if row.get("交付模式") == "direct" or _declares_direct_export(
                direct_directory
            ):
                try:
                    from pdf2zh.retain_direct import read_direct_export

                    direct = read_direct_export(direct_directory)
                except (ImportError, OSError, ValueError, TypeError):
                    direct = None
                restored.append(
                    {
                        "source": row.get("源文件", ""),
                        "mono": direct.get("mono") if direct else None,
                        "dual": direct.get("dual") if direct else None,
                        "quality_state": "unverified" if direct else "blocked",
                        "diagnostic_dir": str(direct_directory),
                        "delivery_mode": "direct",
                        "status": "success" if direct else "failed",
                        "error": None if direct else "直接导出文件缺失或记录无效。",
                        "batch_report": str(report_path),
                    }
                )
                continue
            quality = inside_batch(details.get("quality_report"))
            if quality is None:
                artifact = mono or dual
                quality = (
                    (artifact.parent / "quality-report.json") if artifact else None
                )
            if quality is None or not quality.is_file():
                from pdf2zh.batch import _safe_stem

                directory = inside_batch(row.get("诊断目录"))
                if directory is None:
                    directory = (
                        batch_dir
                        / f"{index:03d}-{_safe_stem(Path(row.get('源文件') or 'paper.pdf'))}"
                    )
                status = row.get("状态") or ("success" if mono or dual else "failed")
                restored.append(
                    {
                        "source": row.get("源文件", ""),
                        "mono": (
                            str(mono)
                            if status in {"success", "review_required"}
                            and mono
                            and mono.is_file()
                            else None
                        ),
                        "dual": (
                            str(dual)
                            if status in {"success", "review_required"}
                            and dual
                            and dual.is_file()
                            else None
                        ),
                        "diagnostic_dir": str(directory),
                        "status": status,
                        "error": row.get("错误"),
                        "batch_report": str(report_path),
                    }
                )
                continue
            try:
                current = json.loads((quality.parent / "retain-spec.json").read_text())
            except (OSError, ValueError):
                current = {}

            def current_artifact(kind, fallback):
                configured = (
                    inside_batch(current.get(kind))
                    if isinstance(current, dict)
                    else None
                )
                if (
                    configured
                    and configured.parent == quality.parent
                    and configured.is_file()
                ):
                    return configured
                if fallback and fallback.is_file():
                    return fallback
                marked = (
                    inside_batch(str(fallback.with_name(fallback.stem + ".待复核.pdf")))
                    if fallback
                    else None
                )
                return marked if marked and marked.is_file() else None

            mono = current_artifact("mono", mono)
            dual = current_artifact("dual", dual)
            item = {
                "source": row.get("源文件", ""),
                "mono": str(mono) if mono and mono.is_file() else None,
                "dual": str(dual) if dual and dual.is_file() else None,
                "error": row.get("错误"),
                "batch_report": str(report_path),
            }
            if not item["mono"] and not item["dual"]:
                item.update(
                    diagnostic_dir=str(quality.parent), status=row.get("状态", "failed")
                )
            restored.append(item)
        if restored:
            return restored
    return []


def failure_summary(items):
    from collections import Counter

    counts = Counter()
    for out in diagnostic_directories(items):
        try:
            report = json.loads((out / "quality-report.json").read_text())
            if quality_state(report) == "blocked":
                counts.update(
                    i["type"]
                    for p in report["pages"]
                    for i in p["issues"]
                    if i.get("severity") == "critical"
                )
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return "；".join(
        f"{issue_label(kind)} {count} 处" for kind, count in counts.items()
    )


def inspect_outputs(zotero_items):
    directories = diagnostic_directories(zotero_items)
    actionable = set(output_directories(zotero_items))
    rows = []
    files = []
    choices = []
    for item in zotero_items or []:
        from pdf2zh.retain_presentation import _declares_direct_export

        direct_anchor = (
            item.get("diagnostic_dir") or item.get("mono") or item.get("dual")
        )
        if direct_anchor:
            direct_directory = (
                Path(direct_anchor).resolve()
                if item.get("diagnostic_dir")
                else Path(direct_anchor).resolve().parent
            )
            if item.get("delivery_mode") == "direct" or _declares_direct_export(
                direct_directory
            ):
                continue
        out = Path(item["diagnostic_dir"]) if item.get("diagnostic_dir") else None
        if item.get("status") in {"failed", "paused", "cancelled"} and (
            not out or not (out / "quality-report.json").is_file()
        ):
            labels = {
                "failed": "处理失败",
                "paused": "资源保护暂停",
                "cancelled": "已取消",
            }
            error = item.get("error") or "尚未生成逐页质量报告。"
            if "CoreML" in error and "Error in building plan" in error:
                error = "页面版式识别失败：CoreML 无法创建运行计划。最新版已改用 CPU 识别，请重新处理。"
            if item["status"] == "paused" and "memory_pressure" in error:
                error = "系统内存压力持续偏高，已暂停本篇处理。任务记录和已完成缓存已保留；内存恢复后，保持缓存开启可重新开始。"
            rows.append(
                f"**{item.get('source','论文')}**：{labels[item['status']]}。\n\n{error}"
            )
            report = item.get("batch_report")
            if report and Path(report).is_file() and report not in files:
                files.append(report)
    for out in directories:
        files.append(str(out / "quality-report.json"))
        try:
            q = json.loads((out / "quality-report.json").read_text())
            if not isinstance(q, dict) or not isinstance(q.get("pages"), list):
                raise ValueError("Invalid report")
            if any(
                not isinstance(p, dict)
                or not isinstance(p.get("issues"), list)
                or "status" not in p
                or "page" not in p
                for p in q["pages"]
            ):
                raise ValueError("Invalid page report")
        except (OSError, ValueError):
            rows.append(f"**{out.name}**：质量报告无法读取，已阻止导出。请重新质检。")
            continue
        blocked_pages = sum(
            quality_state({"pages": [p]}) == "blocked" for p in q["pages"]
        )
        counts = {
            s: sum(
                p["status"] == s and quality_state({"pages": [p]}) != "blocked"
                for p in q["pages"]
            )
            for s in LABELS
        }
        rows.append(
            f"**{out.name}**：规则通过 {counts['rules_pass']} 页，视觉待复核 {counts['needs_visual']} 页，人工待核对 {counts['needs_human']} 页。视觉已完成 {sum(p.get('visual_status')=='complete' for p in q['pages'])} 页。"
        )
        if blocked_pages:
            rows.append(f"严重问题 {blocked_pages} 页。")
        state = quality_state(q)
        rows.append(
            {
                "blocked": "状态：质检阻止导出",
                "review_required": "状态：待复核",
                "rules_pass": "状态：规则检查通过",
            }[state]
        )
        if state == "blocked":
            rows.append(
                "**质检阻止导出**："
                + failure_summary([{"diagnostic_dir": str(out)}])
                + "。已保留原文与完成的译段，请修复后重试。"
            )
            for page in q["pages"]:
                issues = [i for i in page["issues"] if i.get("severity") == "critical"]
                if issues:
                    examples = list(
                        dict.fromkeys(
                            f"{i.get('paragraph_id','')}：{issue_label(i['type'])}"
                            for i in issues
                        )
                    )[:4]
                    rows.append(f"- 第 {page['page']} 页：" + "；".join(examples))
            files.extend(str(f) for f in sorted(out.glob("quality-failure-*.json")))
        if out not in actionable or state == "blocked":
            continue
        spec = json.loads((out / "retain-spec.json").read_text())
        for page in q["pages"]:
            for issue in page["issues"]:
                if (
                    issue.get("source") == "translation_rules"
                    or issue.get("source") == "vision"
                    or issue.get("type") == "cross_page_fallback"
                ):
                    ident = issue["paragraph_id"]
                    if ident and ident in {
                        i["item_id"]
                        for i in spec.get("pages", {}).get(str(page["page"] - 1), [])
                    }:
                        value = str(out) + "::" + ident
                        if value not in [c[1] for c in choices]:
                            choices.append(
                                (
                                    f"第{page['page']}页 {ident} · {issue_label(issue['type'])}",
                                    value,
                                )
                            )
    text = "\n\n".join(rows) or "完成 RetainPDF 翻译后显示逐页报告。"
    text += "\n\n规则通过不代表语义正确；未审查页面不会显示视觉通过。待复核文件需要人工核对后再导入 Zotero。"
    return text, files, choices


def item_from_choice(choice, zotero_items):
    if not choice or "::" not in choice:
        raise ValueError("请先选择待核对段落")
    directory, ident = choice.rsplit("::", 1)
    out = Path(directory).resolve()
    if out not in output_directories(zotero_items):
        raise ValueError("段落不属于当前批次")
    from pdf2zh.retain_presentation import read_quality_state

    if read_quality_state(out) == "blocked":
        raise ValueError("当前质检阻止导出，请先修复严重问题")
    spec = json.loads((out / "retain-spec.json").read_text())
    from pdf2zh.retain_backend import file_digest

    if file_digest(spec["source"]) != spec["source_sha256"]:
        raise ValueError("原文快照已变化，已阻止候选替换")
    item = next(
        (
            i
            for page in spec.get("pages", {}).values()
            for i in page
            if i["item_id"] == ident
        ),
        None,
    )
    if item is None:
        raise ValueError("所选段落已不在当前质检清单中，请刷新质量面板")
    return out, spec, item


def _current_pdf(out, spec, zotero_items, kind):
    out = Path(out).resolve()
    path = next(
        (
            Path(entry[kind])
            for entry in zotero_items
            if entry.get(kind)
            and Path(entry[kind]).resolve().parent == out
            and Path(entry[kind]).is_file()
        ),
        None,
    )
    if path is None:
        configured = Path(spec.get(kind, ""))
        if configured.is_file() and configured.resolve().parent == out:
            path = configured
    if path is None:
        raise ValueError(f"当前批次缺少可用的 {kind} 译文 PDF，未执行替换")
    return path


def candidate_review_guidance(item, issues):
    """Turn the selected audit findings into focused instructions for a draft only."""
    types = {issue.get("type") for issue in issues}
    guidance = []
    if "negation_requires_review" in types:
        guidance.append("逐句核对否定、缺失和排除关系，不能省略或反转原文极性。")
        source = item.get("source_text", "").casefold()
        if "non-radioactive" in source:
            guidance.append(
                "本段 non-radioactive / non-radioactive-labelled 应译为“非放射性标记的”，不能译为“放射性标记的”。"
            )
    if "uncertainty_requires_review" in types:
        guidance.append(
            "保留 may、might、likely、suggest 等不确定程度，不得改写成确定结论。"
        )
    if "incubation_conditions_requires_review" in types:
        guidance.append(
            "逐项核对孵育或培养的温度、时长与操作之间的对应关系；不得调换温度和时间，不得把培养条件改成作用机制。"
        )
    if any("protected" in str(kind) or "anchor" in str(kind) for kind in types):
        guidance.append("所有形如 {v...} 的公式与保护占位符必须逐字保留。")
    if not guidance:
        return ""
    return (
        "候选重译的重点复核要求：" + " ".join(guidance) + " 只输出完整译文，不附解释。"
    )


def add_candidate_review_focus(translator, guidance):
    """Append audit focus after the user's normal prompt without replacing it."""
    if not guidance:
        return
    original = getattr(translator, "prompt", None)
    if not callable(original):
        return

    def focused_prompt(text, prompt_template=None):
        messages = original(text, prompt_template)
        if not isinstance(messages, list) or not messages:
            return messages
        messages = [dict(message) for message in messages]
        messages.insert(0, {"role": "system", "content": guidance})
        return messages

    translator.prompt = focused_prompt


def candidate_review_text(candidate):
    """Render a candidate as readable review material instead of raw JSON."""
    lines = [
        f"段落：{candidate.get('paragraph_id','')}",
        "状态：待人工确认；当前正式译文尚未替换。",
        "",
        "【原文】",
        str(candidate.get("source", "")),
        "",
        "【当前译文】",
        str(candidate.get("original_translation", "")),
        "",
        "【重译候选】",
        str(candidate.get("candidate", "")),
        "",
        "【复核证据】",
    ]
    evidence = candidate.get("evidence") or []
    if not evidence:
        lines.append("无附加质检证据。")
    for issue in evidence:
        page = issue.get("source_page")
        kind = issue_label(issue.get("type"))
        location = f"第 {page} 页" if page else "来源页未记录"
        lines.append(
            f"- {location} · {kind} · {issue.get('severity','未分级')}：{issue.get('expected_behavior') or issue.get('evidence') or '需要人工对照原文核查。'}"
        )
    quality = candidate.get("quality") or {}
    lines.extend(
        [
            "",
            "【结构校验】",
            (
                "通过"
                if not quality.get("failure") and not quality.get("errors")
                else "需复核：" + str(quality.get("errors") or quality.get("failure"))
            ),
        ]
    )
    lines.extend(
        ["", "候选不会自动进入正式译文；只有点击“接受候选并重新排版检查”后才会替换。"]
    )
    return "\n".join(lines)


def semantic_candidate(
    choice, zotero_items, *, translator_class, envs, prompt="", cancel_event=None
):
    from string import Template
    from pdf2zh.retain_resources import PhaseLease

    out, spec, item = item_from_choice(choice, zotero_items)
    evidence = [
        p
        for page in json.loads((out / "quality-report.json").read_text())["pages"]
        for p in page["issues"]
        if p["paragraph_id"] == item["item_id"]
    ]
    from pdf2zh.term_library import library_from_spec

    term_library = library_from_spec(spec)
    guidance = candidate_review_guidance(item, evidence)
    translator = translator_class(
        "en",
        "zh",
        "",
        envs=envs,
        prompt=Template(prompt) if prompt else None,
        ignore_cache=True,
    )
    translator.term_library = term_library
    if term_library is not None:
        translator.add_cache_impact_parameters("term_library", term_library.fingerprint)
    add_candidate_review_focus(translator, guidance)
    translator.strict_output = True
    translator.cancellation_event = cancel_event
    if getattr(translator, "is_hy_mt2", False):
        translator.options.update(num_ctx=4096, num_predict=2048)
    from pdf2zh.retain_resources import (
        ResourceMonitor,
        ResourcePolicy,
        ResourcePauseRequested,
        process_tree_rss_bytes,
        process_tree_physical_footprint_bytes,
    )
    from pdf2zh.retain_backend import _cancel
    from pdf2zh.retain_paths import managed_ollama_host, read_model_process_id

    is_ollama = translator_class.__name__ == "OllamaTranslator"
    managed_host = managed_ollama_host(envs) if is_ollama else None

    def resource(pid, reader):
        own = reader(pid)
        model_pid = read_model_process_id() if is_ollama else None
        if model_pid is None or own is None:
            return own
        remote = reader(model_pid)
        return own + remote if remote is not None else None

    with PhaseLease(
        stage="semantic_candidate", timeout=None, cancel_event=cancel_event
    ):
        resource_policy = ResourcePolicy.for_runtime()
        monitor = ResourceMonitor(
            rss_reader=lambda pid: resource(pid, process_tree_rss_bytes),
            physical_reader=lambda pid: resource(
                pid, process_tree_physical_footprint_bytes
            ),
            policy=resource_policy,
        ).start()

        class Cancel:
            def is_set(self):
                return monitor.paused or bool(cancel_event and cancel_event.is_set())

        guard = Cancel()
        translator.cancellation_event = guard
        try:
            from pdf2zh.retain_resources import read_system_memory_pressure

            while resource_policy.should_wait_for_pressure(
                read_system_memory_pressure()
            ):
                atomic_json(
                    out / "semantic-progress.json",
                    {
                        "stage": "queued",
                        "paragraph_id": item["item_id"],
                        "reason": "memory pressure; model not loaded",
                    },
                )
                _cancel(guard)
                import time

                time.sleep(0.25)
            text, quality = translate_checked(
                item["source_text"],
                translator,
                lang_out="zh",
                cancel=guard,
                term_library=term_library,
            )
            monitor.raise_if_paused()
        except BaseException:
            if monitor.paused:
                atomic_json(
                    out / "semantic-progress.json",
                    {
                        "stage": "paused",
                        "paragraph_id": item["item_id"],
                        "reason": monitor.pause_reason,
                    },
                )
                raise ResourcePauseRequested(
                    "语义候选资源保护暂停，原译文保持原样：" + str(monitor.pause_reason)
                )
            raise
        finally:
            # Only this project-owned single-slot model is released; other servers remain untouched.
            if managed_host:
                import requests

                try:
                    model_name = envs.get("OLLAMA_MODEL") or getattr(
                        translator, "model", None
                    )
                    if model_name:
                        requests.post(
                            managed_host + "/api/generate",
                            json={
                                "model": model_name,
                                "keep_alive": 0,
                                "stream": False,
                            },
                            timeout=30,
                        ).raise_for_status()
                finally:
                    monitor.stop()
                    monitor.write_jsonl(out / "semantic-resources.jsonl")
                    atomic_json(
                        out / "semantic-resources-summary.json", monitor.summary()
                    )
            else:
                monitor.stop()
                monitor.write_jsonl(out / "semantic-resources.jsonl")
                atomic_json(out / "semantic-resources-summary.json", monitor.summary())
    if guidance and any(
        marker in text
        for marker in ("候选重译的重点复核要求", "只输出完整译文，不附解释")
    ):
        raise ValueError(
            "候选译文混入了质检提示，已丢弃；正式译文未改变，请重试或人工核对。"
        )
    candidate = {
        "id": uuid.uuid4().hex,
        "paragraph_id": item["item_id"],
        "source": item["source_text"],
        "original_translation": item["translated_text"],
        "candidate": text,
        "quality": quality,
        "inference": __import__(
            "pdf2zh.retain_backend", fromlist=["translation_inference"]
        ).translation_inference(translator_class, translator, envs, prompt, "en", "zh"),
        "source_sha256": spec.get("source_sha256"),
        "base_digest": digest(item),
        "status": "pending",
        "evidence": evidence,
    }
    atomic_json(out / "semantic-candidates" / f"{candidate['id']}.json", candidate)
    return candidate


def _publish_candidate(
    out, spec, item, updated, q, zotero_items, path, candidate, target
):
    """Publish the PDF pair and metadata together, restoring snapshots on error."""
    import shutil
    from pdf2zh.retain_backend import cache_root, PARSER_VERSION, QUALITY_VERSION

    pairs = []
    for kind in ("mono", "dual"):
        old = _current_pdf(out, spec, zotero_items, kind)
        rendered = Path(updated[kind])
        if not rendered.is_file():
            raise ValueError(f"候选缺少 {kind} PDF，未执行替换")
        final = old if "待复核" in old.name else old.with_name(old.stem + ".待复核.pdf")
        previous = old.with_name(
            old.stem + ".before-confirmation-" + candidate["id"][:8] + ".pdf"
        )
        pairs.append((kind, old, rendered, final, previous))
    accepted = deepcopy(candidate)
    accepted.update(status="accepted", confirmed_version=str(target))
    approved = (
        out
        / "accepted-translations"
        / f"{digest([candidate['source_sha256'],candidate['paragraph_id']])}.json"
    )
    scope = {
        "source": candidate["source_sha256"],
        "text": candidate["source"],
        "math": item.get("inline_math", []),
        "parser": PARSER_VERSION,
        "quality": QUALITY_VERSION,
        "inference": candidate.get("inference"),
    }
    global_cache = (
        cache_root() / "confirmed-translations" / f"{digest(scope)}.json"
        if candidate.get("inference")
        else None
    )
    files = [path, approved, out / "retain-spec.json", out / "quality-report.json"]
    files.extend(
        out / "page-quality" / f"page-{p['page']:04d}" / "quality-report.json"
        for p in q["pages"]
    )
    for _, old, _, final, previous in pairs:
        files.extend([old, final, previous])
    if global_cache:
        files.append(global_cache)
    backups = target / "publication-backup"
    backups.mkdir(exist_ok=True)
    snapshots = []
    for number, file in enumerate(dict.fromkeys(files)):
        backup = backups / f"{number:04d}" if file.exists() else None
        if backup:
            shutil.copy2(file, backup)
        snapshots.append((file, backup))
    journal = target / "publication.json"
    atomic_json(
        journal,
        {
            "status": "publishing",
            "snapshots": [
                {"path": str(file), "backup": str(backup) if backup else None}
                for file, backup in snapshots
            ],
        },
    )
    try:
        for kind, old, rendered, final, previous in pairs:
            # Preserve the rendered comparison version; publish a copy with
            # an atomic final-name replacement instead of consuming it.
            staged = target / f"publish.{kind}.pdf"
            shutil.copy2(rendered, staged)
            old.replace(previous)
            staged.replace(final)
            updated[kind] = str(final)
        atomic_json(out / "retain-spec.json", updated)
        save_quality(out, q)
        atomic_json(approved, accepted)
        if global_cache:
            atomic_json(
                global_cache,
                {
                    "scope": scope,
                    "candidate": accepted,
                    "integrity": digest([scope, accepted]),
                },
            )
        # The candidate becomes accepted only after both PDFs and all reports
        # and cache writes succeed. The phase lease covers this whole section.
        atomic_json(path, accepted)
        atomic_json(journal, {"status": "committed"})
    except Exception as exc:
        recovery_errors = []
        for file, backup in reversed(snapshots):
            try:
                if backup:
                    file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(backup, file)
                else:
                    file.unlink(missing_ok=True)
            except OSError as error:
                recovery_errors.append(f"{file}: {error}")
        atomic_json(
            journal,
            {
                "status": "recovery_required" if recovery_errors else "rolled_back",
                "error": str(exc),
                "recovery_errors": recovery_errors,
                "snapshots": [
                    {"path": str(file), "backup": str(backup) if backup else None}
                    for file, backup in snapshots
                ],
            },
        )
        if recovery_errors:
            raise RuntimeError(
                "候选替换失败且回退未完成，请检查 publication.json；禁止导入该版本"
            ) from exc
        return {
            "status": "failed",
            "message": "候选替换失败，已恢复原 PDF、报告及缓存；候选保持待确认。",
        }
    for entry in zotero_items:
        for kind, old, _, final, _ in pairs:
            if entry.get(kind) and Path(entry[kind]).resolve() == old.resolve():
                entry[kind] = str(final)
    return {
        "status": "accepted",
        "message": "已接受候选并重新检查排版；保留修改前版本，视觉复核需重新执行。",
    }


def resolve_candidate(choice, zotero_items, candidate_id, *, accept):
    from pdf2zh.retain_backend import _run_renderer
    from pdf2zh.retain_resources import PhaseLease, PhaseBusy

    try:
        with PhaseLease(stage="candidate_render", timeout=2):
            # Re-read under the lease: concurrent accepts must not publish a
            # snapshot loaded before another confirmation updated the document.
            return _resolve_candidate_locked(
                choice, zotero_items, candidate_id, accept, _run_renderer
            )
    except PhaseBusy:
        return {
            "status": "busy",
            "message": "本地模型阶段仍在运行；候选保持待确认，请稍后重试接受。",
        }


def _resolve_candidate_locked(choice, zotero_items, candidate_id, accept, renderer):
    from pdf2zh.retain_quality import (
        validate_cached_translation,
        refresh_translation_warnings,
    )

    out, spec, item = item_from_choice(choice, zotero_items)
    from pdf2zh.term_library import library_from_spec

    term_library = library_from_spec(spec)
    if not re.fullmatch(r"[0-9a-f]{32}", candidate_id or ""):
        raise ValueError("候选编号无效")
    path = out / "semantic-candidates" / f"{candidate_id}.json"
    candidate = json.loads(path.read_text())
    if candidate["paragraph_id"] != item["item_id"] or candidate[
        "base_digest"
    ] != digest(item):
        raise ValueError("原译文已变化，请重新生成候选")
    if candidate["status"] != "pending":
        raise ValueError("该候选已经处理")
    if not accept:
        candidate["status"] = "rejected"
        atomic_json(path, candidate)
        return {"status": "rejected", "message": "已拒绝候选；正式译文保持原样。"}
    if (
        candidate.get("id") != candidate_id
        or candidate.get("source") != item["source_text"]
        or candidate.get("source_sha256") != spec.get("source_sha256")
        or not validate_cached_translation(
            item["source_text"],
            candidate.get("candidate"),
            candidate.get("quality"),
            term_library=term_library,
        )
    ):
        return {
            "status": "blocked",
            "message": "候选结构校验失败（数字、单位、公式或校验记录不一致）；原译文未替换，请重新生成候选。",
        }
    candidate["quality"] = refresh_translation_warnings(
        item["source_text"], candidate["candidate"], candidate["quality"]
    )
    updated = deepcopy(spec)
    for page in updated["pages"].values():
        for i in page:
            if i["item_id"] == candidate["paragraph_id"]:
                i.update(
                    translated_text=candidate["candidate"], quality=candidate["quality"]
                )
    target = out / "confirmed-versions" / candidate["id"]
    updated["mono"] = str(target / "confirmed.mono.pdf")
    updated["dual"] = str(target / "confirmed.dual.pdf")
    target.mkdir(parents=True, exist_ok=True)
    renderer(updated, target, None)
    q = json.loads((target / "quality-report.json").read_text())
    if quality_state(q) == "blocked":
        candidate["status"] = "repair_failed"
        atomic_json(path, candidate)
        return {
            "status": "blocked",
            "message": "候选排版引入严重问题，已保留诊断材料，原版本未替换。",
        }
    for page in q["pages"]:
        page["visual_status"] = "pending"
        if page["status"] == "rules_pass":
            page["status"] = "needs_visual"
            page["label"] = LABELS["needs_visual"]
    q["export_status"] = "review_required"
    return _publish_candidate(
        out, spec, item, updated, q, zotero_items, path, candidate, target
    )


def review_tasks(out, *, fixed=False):
    import fitz

    out = Path(out)
    q = json.loads((out / "quality-report.json").read_text())
    spec = json.loads((out / "retain-spec.json").read_text())
    mono = Path(spec.get("mono", ""))
    if not mono.is_file():
        raise ValueError("retain-spec.json 指向的当前单语译文不存在")
    tasks = []
    image_dir = out / "visual-crops"
    image_dir.mkdir(exist_ok=True)
    with fitz.open(spec["source"]) as src, fitz.open(mono) as dst:
        for page_number in choose_visual_pages(q, fixed=fixed):
            index = page_number - 1
            page = next(p for p in q["pages"] if p["page"] == page_number)
            items = spec.get("pages", {}).get(str(index), [])
            flagged = {p["paragraph_id"] for p in page["issues"]}
            # Every paragraph on selected pages is a local paired crop. This also
            # covers all marked regions; text is never truncated for a budget.
            for item in items:
                obs = next(
                    (
                        o
                        for o in page["rendered_paragraphs"]
                        if o["paragraph_id"] == item["item_id"]
                    ),
                    None,
                )
                region = fitz.Rect(item["bbox"])
                if obs and obs.get("actual_bbox"):
                    region |= fitz.Rect(obs["actual_bbox"])
                region = (
                    fitz.Rect(
                        region.x0 - 8, region.y0 - 8, region.x1 + 8, region.y1 + 8
                    )
                    & src[index].rect
                )
                images = []
                for name, doc in [("source", src), ("target", dst)]:
                    path = image_dir / f"{item['item_id']}-{name}.png"
                    scale = min(2, 1280 / max(region.width, region.height))
                    doc[index].get_pixmap(
                        matrix=fitz.Matrix(scale, scale), clip=region, alpha=False
                    ).save(path)
                    images.append(str(path))
                quality = item.get("quality", {})
                proofs = quality.get("checked_chunks", [])
                chunks = []
                for proof in proofs:
                    a, b = proof["source"], proof["target"]
                    for token, value in quality.get(
                        "source_protection_map", {}
                    ).items():
                        a = a.replace(token, value)
                    for token, value in quality.get("protection_map", {}).items():
                        b = b.replace(token, value)
                    chunks.append((a, b))
                canonical = lambda text: re.sub(r"\s+", "", text)
                reliable = (
                    len(chunks) > 1
                    and canonical(" ".join(a for a, b in chunks))
                    == canonical(item["source_text"])
                    and canonical(" ".join(b for a, b in chunks))
                    == canonical(item["translated_text"])
                )
                if not reliable:
                    chunks = [(item["source_text"], item["translated_text"])]
                for part, (a, b) in enumerate(chunks):
                    for formula in item.get("inline_math", []):
                        a = a.replace(formula["token"], formula["text"])
                        b = b.replace(formula["token"], formula["text"])
                    tasks.append(
                        {
                            "task_id": item["item_id"]
                            + (f"-part-{part+1}" if reliable else ""),
                            "page": page_number,
                            "paragraph_id": item["item_id"],
                            "source_text": a,
                            "target_text": b,
                            "chunk_index": part,
                            "chunk_count": len(chunks),
                            "coverage": (
                                "full_checked_chunks" if reliable else "full_paragraph"
                            ),
                            "images": images,
                            "pdf_region": list(region),
                            "risk_triggered": item["item_id"] in flagged,
                        }
                    )
    atomic_json(out / "visual-tasks.json", tasks)
    return tasks


def review_outputs(zotero_items, *, fixed=False, cancel_event=None, session=None):
    from pdf2zh.retain_vision import VisionSession, ReviewImage
    from pdf2zh.retain_resources import ResourcePauseRequested

    own = session is None
    session = session or VisionSession()
    summaries = []
    try:
        for out in output_directories(zotero_items):
            tasks = review_tasks(out, fixed=fixed)
            q = json.loads((out / "quality-report.json").read_text())
            checkpoint = out / "visual-progress.json"
            completed = {}
            stop_reason = None
            selected = {t["page"] for t in tasks}
            for p in q["pages"]:
                if p["page"] in selected:
                    p["visual_status"] = "pending"
                    if p["status"] == "rules_pass":
                        p["status"] = "needs_visual"
                        p["label"] = LABELS["needs_visual"]
            save_quality(out, q)
            for task in tasks:
                if cancel_event is not None and cancel_event.is_set():
                    stop_reason = "cancelled"
                    break
                images = [
                    ReviewImage(path, task["page"] - 1, tuple(task["pdf_region"]), role)
                    for path, role in zip(task["images"], ("source", "translation"))
                ]
                try:
                    result = session.review(
                        page_index=task["page"] - 1,
                        paragraphs=[
                            {
                                "paragraph_id": task["paragraph_id"],
                                "source_text": task["source_text"],
                                "target_text": task["target_text"],
                            }
                        ],
                        images=images,
                        cancel_event=cancel_event,
                    )
                except Exception as exc:
                    result = {
                        "status": "needs_visual",
                        "reviewed": False,
                        "reason": str(exc),
                    }
                completed[task["task_id"]] = result
                atomic_json(
                    out / "visual-reviews" / f"{task['task_id']}.json",
                    {"task": task, "result": result},
                )
                page = next(p for p in q["pages"] if p["page"] == task["page"])
                page["issues"] = [
                    i
                    for i in page["issues"]
                    if not (
                        i.get("source") == "vision"
                        and i.get("task_id", i["paragraph_id"]) == task["task_id"]
                    )
                ]
                for finding in result.get("findings", []):
                    page["issues"].append(
                        {
                            "id": digest([task["task_id"], finding])[:20],
                            "task_id": task["task_id"],
                            "paragraph_id": finding["paragraph_id"],
                            "type": finding["type"],
                            "source": "vision",
                            "evidence": finding,
                            "original_evidence": finding["source_evidence"],
                            "region": finding["pdf_region"],
                            "severity": finding["severity"],
                            "round": 0,
                            "status": "needs_human_review",
                        }
                    )
                    page["status"] = "needs_human"
                    page["label"] = LABELS["needs_human"]
                    if not task["risk_triggered"]:
                        # A sample revealed a potential miss. Expand to every
                        # page with this paragraph role/layout rather than a percentage.
                        page["sampling_miss"] = True
                        if not q.get("sampling_expansion"):
                            more = review_tasks(out, fixed=True)
                            known = {t["task_id"] for t in tasks}
                            tasks.extend(t for t in more if t["task_id"] not in known)
                            for p in q["pages"]:
                                if p.get("visual_status") != "complete":
                                    p["visual_status"] = "pending"
                                if p["status"] == "rules_pass":
                                    p["status"] = "needs_visual"
                                    p["label"] = LABELS["needs_visual"]
                            q["sampling_expansion"] = {
                                "required": False,
                                "expanded": True,
                                "reason": "unflagged sample finding",
                                "matching_layout": "paragraph",
                                "pages": [p["page"] for p in q["pages"]],
                            }
                if not result.get("reviewed"):
                    page["visual_status"] = "pending"
                    page.setdefault("review_errors", []).append(
                        {
                            "paragraph_id": task["paragraph_id"],
                            "reason": result.get("reason", "incomplete review"),
                        }
                    )
                    if (
                        "resource_pause" in result.get("reason", "")
                        or "memory_pressure" in result.get("reason", "")
                        or "swap_growth" in result.get("reason", "")
                    ):
                        stop_reason = result["reason"]
                        break
                atomic_json(
                    checkpoint,
                    {
                        "stage": "visual",
                        "completed": completed,
                        "total": len(tasks),
                        "paused": False,
                    },
                )
                save_quality(out, q)
            for page in q["pages"]:
                rows = [
                    completed.get(t["task_id"], {})
                    for t in tasks
                    if t["page"] == page["page"]
                ]
                if rows and all(r.get("reviewed") for r in rows):
                    page["visual_status"] = "complete"
                    if not page["issues"]:
                        page["status"] = "rules_pass"
                        page["label"] = LABELS["rules_pass"]
            q["visual_model"] = "mlx-community/Qwen3-VL-2B-Instruct-4bit"
            q["visual_review_is_semantic_acceptance"] = False
            q["export_status"] = (
                "blocked"
                if q["hard_failure"]
                else (
                    "review_required"
                    if any(
                        p["issues"] or p["visual_status"] == "pending"
                        for p in q["pages"]
                    )
                    else "rules_pass"
                )
            )
            if q["export_status"] == "review_required":
                mark_review_files(
                    out,
                    zotero_items,
                    json.loads((out / "retain-spec.json").read_text()),
                )
            save_quality(out, q)
            atomic_json(
                checkpoint,
                {
                    "stage": "paused" if stop_reason else "visual_complete",
                    "completed": completed,
                    "total": len(tasks),
                    "paused": bool(stop_reason),
                    "reason": stop_reason,
                },
            )
            summaries.append(
                {
                    "output": str(out),
                    "tasks": len(tasks),
                    "reviewed": sum(
                        bool(r.get("reviewed")) for r in completed.values()
                    ),
                    "reason": stop_reason,
                }
            )
            if stop_reason:
                break
    finally:
        if own:
            session.close()
    if own:
        repair_outputs(zotero_items, cancel_event=cancel_event)
    return summaries


def repair_outputs(zotero_items, *, cancel_event=None):
    """After the visual model exits, bounded layout repair leaves changed pages pending."""
    from pdf2zh.retain_audit import bounded_repair, HARD
    from pdf2zh.retain_backend import _run_renderer
    from pdf2zh.retain_resources import PhaseLease
    import shutil

    summaries = []
    for out in output_directories(zotero_items):
        spec = json.loads((out / "retain-spec.json").read_text())
        before = json.loads((out / "quality-report.json").read_text())
        iteration = int(spec.get("repair_round", 0)) + 1
        while iteration < 3:
            proposal = deepcopy(before)
            for page in proposal["pages"]:
                for problem in page["issues"]:
                    if problem["source"] == "vision" and problem["type"] in {
                        "text_cutoff",
                        "text_overflow",
                    }:
                        obs = next(
                            (
                                o
                                for o in page["rendered_paragraphs"]
                                if o["paragraph_id"] == problem["paragraph_id"]
                            ),
                            None,
                        )
                        # Vision evidence alone cannot authorize expanding a box.
                        if (
                            obs
                            and obs.get("actual_bbox")
                            and obs["actual_bbox"][3] > obs["content_bbox"][3] + 1
                        ):
                            problem["type"] = "text_overflow"
            candidate, changes = bounded_repair(proposal, spec, round=iteration)
            if not changes:
                if iteration == 1:
                    iteration = 2
                    candidate, changes = bounded_repair(proposal, spec, round=iteration)
                    if not changes:
                        break
                else:
                    break
            attempt = out / "visual-repairs" / f"round-{iteration}"
            attempt.mkdir(parents=True, exist_ok=True)
            candidate["mono"] = str(attempt / "candidate.mono.pdf")
            candidate["dual"] = str(attempt / "candidate.dual.pdf")
            with PhaseLease(
                stage="render_repair", timeout=None, cancel_event=cancel_event
            ):
                _run_renderer(candidate, attempt, cancel_event)
            after = json.loads((attempt / "quality-report.json").read_text())
            old = {
                (i["paragraph_id"], i["type"])
                for p in before["pages"]
                for i in p["issues"]
                if i["source"] != "vision"
            }
            new = {
                (i["paragraph_id"], i["type"])
                for p in after["pages"]
                for i in p["issues"]
            }
            fallback_changes = [
                c for c in changes if c.get("action") == "fallback_preserve"
            ]
            new_regressions = {
                t for t in (new - old) if t[1] != "preserved_prose_review"
            }
            old_defects = sum(
                1
                for p in before["pages"]
                for i in p["issues"]
                if i["type"]
                in {"text_overflow", "paragraph_collision", "page_overflow"}
            )
            new_defects = sum(
                1
                for p in after["pages"]
                for i in p["issues"]
                if i["type"]
                in {"text_overflow", "paragraph_collision", "page_overflow"}
            )
            improved = (len(new) < len(old)) or (
                bool(fallback_changes) and new_defects < old_defects
            )
            accepted = not after["hard_failure"] and not new_regressions and improved
            atomic_json(
                attempt / "repair-history.json",
                {
                    "round": iteration,
                    "changes": changes,
                    "accepted": accepted,
                    "before": before,
                    "after": after,
                },
            )
            summaries.append(
                {
                    "output": str(out),
                    "round": iteration,
                    "accepted": accepted,
                    "changed": [c["paragraph_id"] for c in changes],
                }
            )
            if not accepted:
                break
            changed = {c["paragraph_id"] for c in changes}
            for page in after["pages"]:
                previous = next(
                    (p for p in before["pages"] if p["page"] == page["page"]), None
                )
                if previous is None:
                    page["visual_status"] = "pending"
                    page["status"] = "needs_human"
                    page["label"] = LABELS["needs_human"]
                    continue
                page["issues"].extend(
                    i for i in previous["issues"] if i["source"] == "vision"
                )
                if any(
                    c in changed
                    for c in [o["paragraph_id"] for o in page["rendered_paragraphs"]]
                ):
                    page["visual_status"] = "pending"
                    page["status"] = (
                        "needs_human"
                        if page["status"] == "needs_human"
                        or any(
                            i["source"] == "vision"
                            and i["type"]
                            not in {
                                "text_cutoff",
                                "text_overflow",
                                "overlap",
                                "small_font",
                            }
                            for i in page["issues"]
                        )
                        else "needs_visual"
                    )
                    page["label"] = LABELS[page["status"]]
                else:
                    page["visual_status"] = previous.get(
                        "visual_status", "not_reviewed"
                    )
            after["export_status"] = "review_required"
            after["repair_history"] = candidate.get("repair_history", [])
            if before.get("provenance"):
                after["provenance"] = before["provenance"]
            for kind in ("mono", "dual"):
                target = _current_pdf(out, spec, zotero_items, kind)
                backup = attempt / ("before." + kind + ".pdf")
                shutil.copyfile(target, backup)
                shutil.copyfile(candidate[kind], target)
                candidate[kind] = str(target)
            mark_review_files(out, zotero_items, candidate)
            save_quality(out, after)
            spec, before = candidate, after
            iteration += 1
    return summaries
