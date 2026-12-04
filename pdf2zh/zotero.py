"""Import translated PDFs into the local Zotero library (Zotero 10+)."""

from __future__ import annotations

import hashlib
import http.client
import json
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

ZOTERO_BASE_URL = "http://127.0.0.1:23119"
OUTPUT_ROOT = (Path.cwd() / "outputs" / "翻译结果").resolve()
MAX_ATTACHMENT_SIZE = 4 * 1024**3


class ZoteroError(RuntimeError):
    """A user-facing problem while connecting to or writing to Zotero."""


def select_translation_files(items, variant):
    """Select the generated mono or dual PDF for each successful paper."""
    if variant not in {"mono", "dual"}:
        raise ZoteroError("请选择单语译文（Mono）或双语对照（Dual）。")

    selected = []
    for item in items or []:
        path = item.get(variant)
        if path:
            selected.append(
                {"source": item.get("source") or Path(path).name, "path": path}
            )
    if not selected:
        label = "单语译文" if variant == "mono" else "双语对照"
        raise ZoteroError(f"当前翻译结果中没有可导入的{label} PDF。")
    return selected


class ZoteroClient:
    """Small stdlib-only client for Zotero 10's authorized local API."""

    def __init__(self, base_url=ZOTERO_BASE_URL, timeout=120):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.server_id = None
        self.api_key = None
        self.remembered = False
        # Never route local library traffic through an environment proxy.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _url(self, path):
        if path.startswith(("http://", "https://")):
            return path
        return f"{self.base_url}/{path.lstrip('/')}"

    def _request(self, method, path, body=None, headers=None):
        request = urllib.request.Request(
            self._url(path), data=body, headers=headers or {}, method=method
        )
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                return response.status, response.headers, response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.headers, exc.read()
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            raise ZoteroError(
                "无法连接 Zotero。请先打开 Zotero，并在“设置 → 高级”中启用“允许本机其他应用与 Zotero 通信”。"
            ) from reason

    @staticmethod
    def _decode_json(status, body, action):
        try:
            data = json.loads(body.decode("utf-8")) if body else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ZoteroError(
                f"Zotero{action}返回了无法识别的数据（HTTP {status}）。"
            ) from exc
        if not isinstance(data, dict):
            raise ZoteroError(f"Zotero{action}返回了无法识别的数据（HTTP {status}）。")
        if status < 200 or status >= 300:
            detail = data.get("message") or data.get("error") or ""
            if status == 403:
                raise ZoteroError(
                    "Zotero 拒绝了本地 API 请求；请确认本地 API 已启用并允许写入。"
                )
            if status == 413:
                raise ZoteroError("Zotero 拒绝了附件：文件超过当前库的存储限制。")
            raise ZoteroError(
                f"Zotero{action}失败（HTTP {status}）{': ' + str(detail) if detail else ''}"
            )
        return data

    def _connect(self):
        status, headers, body = self._request("GET", "/api/")
        if status != 200:
            if status == 403:
                raise ZoteroError(
                    "请在 Zotero“设置 → 高级”中启用“允许本机其他应用与 Zotero 通信”。"
                )
            raise ZoteroError(f"Zotero 本地 API 不可用（HTTP {status}）。")
        self.server_id = headers.get("Zotero-Server-ID")
        api_version = headers.get("Zotero-API-Version")
        if not self.server_id or not api_version:
            raise ZoteroError(
                "当前 Zotero 版本不支持安全的本地 API 写入；需要 Zotero 10 或更新版本。"
            )
        return body

    def _authorize(self):
        if not self.server_id:
            self._connect()
        body = json.dumps({"appName": "PDFMathTranslate"}).encode("utf-8")
        status, _, response = self._request(
            "POST",
            "/api/local/authorize",
            body,
            {
                "Content-Type": "application/json",
                "Zotero-Server-ID": self.server_id,
            },
        )
        if status == 403:
            raise ZoteroError("你拒绝了 Zotero 写入授权；译文仍保留在本地，没有导入。")
        data = self._decode_json(status, response, "授权")
        self.api_key = data.get("key")
        self.remembered = bool(data.get("remember"))
        if not self.api_key:
            raise ZoteroError("Zotero 没有返回本地写入授权。")
        if not self.remembered:
            # Multi-request PDF uploads would otherwise trigger repeated
            # consent dialogs and can hit Zotero's authorization rate limit.
            self.api_key = None
            raise ZoteroError(
                "为安全导入 PDF，请在 Zotero 授权弹窗中选择“始终允许”，再点击导入。"
            )

    def _authorized_request(self, method, path, body=None, headers=None):
        if not self.server_id:
            self._connect()
        if not self.api_key:
            self._authorize()

        request_headers = dict(headers or {})
        request_headers["Zotero-Server-ID"] = self.server_id
        request_headers["Zotero-API-Key"] = self.api_key
        status, response_headers, response = self._request(
            method, path, body, request_headers
        )
        if status == 401:
            # The user may have revoked a previously remembered authorization.
            self.api_key = None
            self._authorize()
            request_headers["Zotero-API-Key"] = self.api_key
            status, response_headers, response = self._request(
                method, path, body, request_headers
            )
        return status, response_headers, response

    def _authorized_json(self, method, path, payload=None, headers=None, action="写入"):
        if payload is None:
            body = None
        elif isinstance(payload, (bytes, bytearray)):
            body = bytes(payload)
        else:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request_headers = dict(headers or {})
        if body is not None:
            request_headers.setdefault("Content-Type", "application/json")
        status, response_headers, response = self._authorized_request(
            method, path, body, request_headers
        )
        return self._decode_json(status, response, action), response_headers

    @staticmethod
    def _validate_pdf(item):
        try:
            path = Path(item["path"]).expanduser().resolve()
        except (OSError, RuntimeError, TypeError) as exc:
            raise ZoteroError("无法读取待导入译文的文件路径。") from exc
        try:
            path.relative_to(OUTPUT_ROOT)
        except ValueError as exc:
            raise ZoteroError(
                "只能导入本次 PDFMathTranslate 生成目录中的译文。"
            ) from exc
        try:
            if not path.is_file() or path.suffix.lower() != ".pdf":
                raise ZoteroError(f"找不到可导入的 PDF：{path.name}")
            size = path.stat().st_size
            if size <= 0 or size >= MAX_ATTACHMENT_SIZE:
                raise ZoteroError(
                    f"PDF 文件大小无效或超过 Zotero 4GB 限制：{path.name}"
                )
            with path.open("rb") as source:
                if not source.read(1024).lstrip().startswith(b"%PDF-"):
                    raise ZoteroError(f"文件不是有效的 PDF：{path.name}")
                source.seek(0)
                digest = hashlib.md5()
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            stat = path.stat()
        except OSError as exc:
            raise ZoteroError(
                f"读取 PDF 失败：{path.name}。请确认文件仍存在且可读取。"
            ) from exc
        return {
            **item,
            "path": path,
            "size": size,
            "md5": digest.hexdigest(),
            "mtime": int(stat.st_mtime * 1000),
        }

    @staticmethod
    def _attachment_data(item, variant):
        variant_label = "单语译文（Mono）" if variant == "mono" else "双语对照（Dual）"
        source_title = Path(item["source"]).stem
        return {
            "itemType": "attachment",
            "linkMode": "imported_file",
            "title": f"{source_title} - {variant_label}",
            "accessDate": "",
            "url": "",
            "note": "",
            "tags": [
                {"tag": "PDFMathTranslate"},
                {"tag": "单语译文" if variant == "mono" else "双语译文"},
            ],
            "relations": {},
            "contentType": "application/pdf",
            "charset": "",
            "filename": item["path"].name,
            "md5": None,
            "mtime": None,
        }

    @staticmethod
    def _created_key(data, index):
        successful = data.get("successful", data.get("success", {}))
        item = successful.get(str(index)) if isinstance(successful, dict) else None
        if isinstance(item, str):
            return item
        if isinstance(item, dict):
            return item.get("key") or item.get("data", {}).get("key")
        return None

    def _create_attachment_records(self, items, variant):
        records = [self._attachment_data(item, variant) for item in items]
        data, _ = self._authorized_json(
            "POST",
            "/api/users/0/items",
            records,
            headers={"Zotero-Write-Token": uuid.uuid4().hex},
            action="创建附件",
        )
        result = []
        failures = data.get("failed", {})
        for index, item in enumerate(items):
            key = self._created_key(data, index)
            if key:
                result.append((item, key, None))
            else:
                failure = (
                    failures.get(str(index), {}) if isinstance(failures, dict) else {}
                )
                message = (
                    failure.get("message", "Zotero 未创建附件记录")
                    if isinstance(failure, dict)
                    else str(failure)
                )
                result.append((item, None, message))
        return result

    def _request_upload(self, item, item_key):
        form = urllib.parse.urlencode(
            {
                "md5": item["md5"],
                "filename": item["path"].name,
                "filesize": str(item["size"]),
                "mtime": str(item["mtime"]),
            }
        ).encode("utf-8")
        data, _ = self._authorized_json(
            "POST",
            f"/api/users/0/items/{item_key}/file",
            form,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "If-None-Match": "*",
            },
            action="申请附件上传",
        )
        return data

    def _upload_file(self, item, upload):
        try:
            parsed = urllib.parse.urlparse(self._url(upload["url"]))
            base = urllib.parse.urlparse(self.base_url)
            upload_port = parsed.port or (443 if parsed.scheme == "https" else 80)
            base_port = base.port or (443 if base.scheme == "https" else 80)
        except (KeyError, TypeError, ValueError) as exc:
            raise ZoteroError("Zotero 返回了无效的本机上传地址。") from exc
        expected_path = f"/api/local/uploads/{upload.get('uploadKey', '')}"
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or upload_port != base_port
            or parsed.path != expected_path
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise ZoteroError("Zotero 返回了非本机上传地址，已停止上传。")
        prefix = upload.get("prefix", "").encode("utf-8")
        suffix = upload.get("suffix", "").encode("utf-8")
        if not upload.get("contentType"):
            raise ZoteroError("Zotero 没有返回附件上传格式。")

        connection = http.client.HTTPConnection(
            parsed.hostname, parsed.port or 80, timeout=self.timeout
        )
        request_path = urllib.parse.urlunsplit(("", "", parsed.path, parsed.query, ""))
        try:
            connection.putrequest("POST", request_path)
            connection.putheader("Content-Type", upload["contentType"])
            connection.putheader(
                "Content-Length", str(len(prefix) + item["size"] + len(suffix))
            )
            connection.endheaders()
            connection.send(prefix)
            with item["path"].open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    connection.send(chunk)
            connection.send(suffix)
            response = connection.getresponse()
            response_body = response.read()
            if response.status != 201:
                detail = response_body.decode("utf-8", errors="replace")[:300]
                raise ZoteroError(
                    f"Zotero 接收 PDF 失败（HTTP {response.status}）{': ' + detail if detail else ''}"
                )
        except OSError as exc:
            raise ZoteroError(
                "上传 PDF 到 Zotero 时连接中断；请检查 Zotero 是否仍在运行。"
            ) from exc
        finally:
            connection.close()

    def _finish_upload(self, item_key, upload_key):
        form = urllib.parse.urlencode({"upload": upload_key}).encode("utf-8")
        self._authorized_json(
            "POST",
            f"/api/users/0/items/{item_key}/file",
            form,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "If-None-Match": "*",
                "Zotero-Write-Token": uuid.uuid4().hex,
            },
            action="完成附件导入",
        )

    def _delete_attachment(self, item_key):
        self._authorized_json(
            "DELETE",
            f"/api/users/0/items/{item_key}",
            headers={"Zotero-Write-Token": uuid.uuid4().hex},
            action="清理未完成附件",
        )

    def import_pdfs(self, items, variant, progress=None, review_confirmed=False):
        from pdf2zh.retain_presentation import current_result_items, read_quality_state

        selected = select_translation_files(current_result_items(items), variant)
        validated = [self._validate_pdf(item) for item in selected]
        for item in selected:
            state = read_quality_state(Path(item["path"]).parent)
            if state == "blocked":
                raise ZoteroError("质检阻止导出，不能导入 Zotero。")
            if state == "review_required" and not review_confirmed:
                raise ZoteroError("请先对照原文核对待复核译文，再确认导入 Zotero。")
        self._connect()
        self._authorize()

        imported, failed = [], []
        total = len(validated)
        # The Zotero API accepts at most 50 items per creation request.
        for offset in range(0, total, 50):
            batch = validated[offset : offset + 50]
            records = self._create_attachment_records(batch, variant)
            for local_index, (item, item_key, error) in enumerate(records):
                index = offset + local_index + 1
                label = item["source"]
                if progress:
                    progress((index - 1) / total, desc=f"正在导入 Zotero：{label}")
                if not item_key:
                    failed.append((label, error or "附件记录创建失败"))
                    continue
                try:
                    upload = self._request_upload(item, item_key)
                    if not upload.get("exists"):
                        if not upload.get("uploadKey") or not upload.get("url"):
                            raise ZoteroError("Zotero 未返回有效的上传凭据。")
                        self._upload_file(item, upload)
                        self._finish_upload(item_key, upload["uploadKey"])
                    imported.append((label, item_key))
                except ZoteroError as exc:
                    try:
                        self._delete_attachment(item_key)
                    except ZoteroError as cleanup_exc:
                        failed.append(
                            (
                                label,
                                f"{exc}（清理 Zotero 中未完成的附件也失败：{cleanup_exc}）",
                            )
                        )
                    else:
                        failed.append((label, str(exc)))
            if progress:
                progress(min((offset + len(batch)) / total, 1), desc="Zotero 导入进度")

        return {"imported": imported, "failed": failed, "variant": variant}


def import_translations_to_zotero(
    items, variant, progress=None, review_confirmed=False
):
    return ZoteroClient().import_pdfs(
        items, variant, progress=progress, review_confirmed=review_confirmed
    )
