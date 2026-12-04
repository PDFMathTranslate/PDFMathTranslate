"""Shared quality state and human-readable labels for GUI, batches and imports."""

from pathlib import Path
import json
import os
import tempfile
import zipfile

ISSUE_LABELS = {
    "missing_translation": "翻译失败",
    "protected_token_mismatch": "公式/保护标记损坏",
    "number_damage": "数字损坏",
    "unit_damage": "单位损坏",
    "missing_rendered_text": "译文未完整显示",
    "missing_node": "原文节点未覆盖",
    "unattributed_rendered_text": "译文层归属异常",
    "formula_damage": "公式损坏",
    "text_overflow": "文字越界",
    "paragraph_collision": "段落重叠",
    "preserved_rule_collision": "译文与原文分隔线相交",
    "preserved_text_covered": "保留的参考文献被遮挡",
    "added_formula_delimiters": "公式多出花括号",
    "chemical_charge_mismatch": "化学电荷符号改变",
    "negation_requires_review": "否定语义",
    "uncertainty_requires_review": "不确定性表述",
    "protected_anchor_fallback_requires_review": "公式/保护标记",
    "cross_page_fallback": "跨页段落",
    "prevention_requires_review": "防止或避免的关系",
    "exclusive_condition_requires_review": "限制条件",
    "additive_relation_requires_review": "递进关系",
    "incubation_conditions_requires_review": "孵育条件",
    "preserved_prose_review": "保留的英文正文",
    "small_font": "字号过小",
    "protected_region_covered": "保留图表被遮挡",
    "page_overflow": "内容超出页面",
    "ambiguous_render_attribution": "译文归属需复核",
}


def issue_label(kind):
    return ISSUE_LABELS.get(kind, "其他质检问题")


def quality_state(report):
    from pdf2zh.retain_audit import HARD

    issues = [i for p in report.get("pages", []) for i in p.get("issues", [])]
    if (
        report.get("hard_failure")
        or report.get("export_status") == "blocked"
        or any(i.get("type") in HARD for i in issues)
    ):
        return "blocked"
    if (
        report.get("export_status") == "review_required"
        or issues
        or any(
            p.get("status") in {"needs_human", "needs_visual"}
            or p.get("visual_status") == "pending"
            for p in report.get("pages", [])
        )
    ):
        return "review_required"
    return "rules_pass"


def _declares_direct_export(directory):
    """Identify the current direct-export mode before consulting any old QA."""
    directory = Path(directory)
    marker = directory / "direct-export.json"
    if marker.exists() or marker.is_symlink():
        return True
    try:
        spec = json.loads((directory / "retain-spec.json").read_text())
    except (OSError, ValueError, TypeError):
        return False
    return isinstance(spec, dict) and spec.get("delivery_mode") == "direct"


def _read_direct_export(directory):
    if not _declares_direct_export(directory):
        return None
    try:
        from pdf2zh.retain_direct import read_direct_export

        return read_direct_export(directory)
    except (ImportError, OSError, ValueError, TypeError):
        return None


def read_quality_state(directory):
    direct = _read_direct_export(directory)
    if _declares_direct_export(directory):
        return "unverified" if direct else "blocked"
    path = Path(directory) / "quality-report.json"
    if not path.exists():
        return "blocked" if (Path(directory) / "retain-spec.json").exists() else None
    try:
        report = json.loads(path.read_text())
        if not isinstance(report, dict) or not isinstance(report.get("pages"), list):
            return "blocked"
        if any(
            not isinstance(p, dict)
            or "page" not in p
            or "status" not in p
            or not isinstance(p.get("issues"), list)
            or any(not isinstance(i, dict) for i in p["issues"])
            for p in report["pages"]
        ):
            return "blocked"
        return quality_state(report)
    except (OSError, ValueError, TypeError, AttributeError):
        return "blocked"


def current_result_items(items):
    """Use the current document snapshot; never advertise stale or blocked PDFs."""
    refreshed = []
    for entry in items or []:
        item = dict(entry)
        anchor = item.get("diagnostic_dir") or item.get("mono") or item.get("dual")
        if not anchor:
            refreshed.append(item)
            continue
        directory = (
            Path(anchor).resolve()
            if item.get("diagnostic_dir")
            else Path(anchor).resolve().parent
        )
        direct_mode = item.get("delivery_mode") == "direct" or _declares_direct_export(
            directory
        )
        if direct_mode:
            item["delivery_mode"] = "direct"
            direct = _read_direct_export(directory)
            item["quality_state"] = "unverified" if direct else "blocked"
            item["status"] = "success" if direct else "failed"
            for kind in ("mono", "dual"):
                item[kind] = direct.get(kind) if direct else None
            if not direct:
                item.update(
                    diagnostic_dir=str(directory),
                    error=item.get("error") or "直接导出文件缺失或记录无效。",
                )
            refreshed.append(item)
            continue
        state = read_quality_state(directory)
        if state is None:
            refreshed.append(item)
            continue
        item["quality_state"] = state
        if state == "blocked":
            item.update(
                mono=None, dual=None, diagnostic_dir=str(directory), status="failed"
            )
        else:
            try:
                spec = json.loads((directory / "retain-spec.json").read_text())
            except (OSError, ValueError):
                spec = {}
            if not isinstance(spec, dict):
                spec = {}
            for kind in ("mono", "dual"):
                value = spec.get(kind) or item.get(kind)
                path = Path(value).resolve() if value else None
                item[kind] = (
                    str(path)
                    if path and path.parent == directory and path.is_file()
                    else None
                )
            item["status"] = (
                "review_required" if state == "review_required" else "success"
            )
        refreshed.append(item)
    return refreshed


def result_downloads(items):
    """Rebuild multi-paper archives from the current snapshots after confirmation."""
    results = {}
    for kind in ("mono", "dual"):
        paths = [Path(i[kind]) for i in items if i.get(kind)]
        if not paths:
            results[kind] = None
        elif len(paths) == 1:
            results[kind] = str(paths[0])
        else:
            roots = {p.parent.parent for p in paths}
            if len(roots) != 1:
                raise ValueError("结果来自不同批次，请分别恢复对应批次。")
            root = roots.pop()
            destination = root / f"current-{kind}.zip"
            fd, temporary = tempfile.mkstemp(
                prefix=f".current-{kind}-", suffix=".zip", dir=root
            )
            os.close(fd)
            try:
                with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
                    for path in paths:
                        archive.write(path, arcname=f"{path.parent.name}/{path.name}")
                os.replace(temporary, destination)
            finally:
                Path(temporary).unlink(missing_ok=True)
            results[kind] = str(destination)
    return results


def import_available(items, review_confirmed=False):
    current = current_result_items(items)
    available = [i for i in current if i.get("mono") or i.get("dual")]
    return bool(available) and (
        review_confirmed
        or not any(i.get("quality_state") == "review_required" for i in available)
    )


def result_report(items):
    from pdf2zh.retain_quality import atomic_json

    directories = {
        (
            Path(i["diagnostic_dir"]).resolve()
            if i.get("diagnostic_dir")
            else Path(i.get("mono") or i["dual"]).resolve().parent
        )
        for i in items
        if i.get("diagnostic_dir") or i.get("mono") or i.get("dual")
    }
    roots = {p.parent for p in directories}
    if len(roots) != 1:
        return None
    root = roots.pop()
    path = root / "current-results.json"
    try:
        report = json.loads((root / "批次结果.json").read_text())
    except (OSError, ValueError):
        report = {}
    if not isinstance(report, dict):
        report = {}
    rows = [dict(r) for r in report.get("论文结果", []) if isinstance(r, dict)]
    for item in items:
        anchor = item.get("diagnostic_dir") or item.get("mono") or item.get("dual")
        directory = (
            Path(anchor).resolve()
            if item.get("diagnostic_dir")
            else Path(anchor).resolve().parent if anchor else None
        )

        def matches(r):
            paths = [
                r.get("单语 PDF"),
                r.get("双语 PDF"),
                (r.get("质量与耗时") or {}).get("quality_report"),
            ]
            return directory is not None and any(
                Path(p).resolve().parent == directory for p in paths if p
            )

        row = next((r for r in rows if matches(r)), None)
        if row is None:
            names = [r for r in rows if r.get("源文件") == item.get("source")]
            row = names[0] if len(names) == 1 else {}
            if not row:
                rows.append(row)
        row.update(
            {
                "源文件": item.get("source", ""),
                "状态": item.get("status", "success"),
                "单语 PDF": item.get("mono"),
                "双语 PDF": item.get("dual"),
            }
        )
        row["状态说明"] = {
            "failed": "处理失败",
            "review_required": "已导出待复核版本",
            "success": "成功",
            "paused": "资源保护暂停，任务记录已保留",
            "cancelled": "已取消，未处理",
        }.get(row["状态"], row["状态"])
        if item.get("quality_state") == "blocked":
            row["状态说明"] = "质检阻止导出"
        if (
            item.get("delivery_mode") == "direct"
            or item.get("quality_state") == "unverified"
        ):
            row.pop("质量与耗时", None)
            row["状态说明"] = (
                "PDF 已导出，可下载。"
                if item.get("status") == "success"
                else "直接导出失败。"
            )
    report.update(
        {
            "论文结果": rows,
            "总数": len(rows),
            "成功数": sum(r["状态"] == "success" for r in rows),
            "待复核数": sum(r["状态"] == "review_required" for r in rows),
            "失败数": sum(r["状态"] == "failed" for r in rows),
            "说明": "当前版本。",
        }
    )
    if not report.get("是否取消") and report["失败数"]:
        report["批次状态"] = (
            "部分失败" if report["成功数"] + report["待复核数"] else "处理失败"
        )
    atomic_json(path, report)
    return str(path)
