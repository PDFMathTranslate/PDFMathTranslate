import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs
from unittest.mock import patch

from pdf2zh.zotero import ZoteroClient, ZoteroError, select_translation_files
import pdf2zh.zotero as zotero


class ZoteroStubHandler(BaseHTTPRequestHandler):
    remembered = True
    created_items = []
    uploaded_bytes = b""
    requests = []
    upload_url_override = None

    def log_message(self, *_args):
        pass

    def _send(self, status, body=b"", headers=None):
        self.send_response(status)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        if body:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/":
            self._send(
                200,
                b"Zotero API",
                {
                    "Zotero-Server-ID": "TESTSERVER",
                    "Zotero-API-Version": "3",
                },
            )
            return
        self._send(404, b"not found")

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        type(self).requests.append((self.path, dict(self.headers), body))
        if self.path == "/api/local/authorize":
            response = json.dumps(
                {"key": "TESTKEY", "remember": self.remembered}
            ).encode()
            self._send(200, response, {"Content-Type": "application/json"})
        elif self.path == "/api/users/0/items":
            type(self).created_items.extend(json.loads(body))
            response = json.dumps(
                {"successful": {"0": {"key": "ATTACH01"}}, "failed": {}}
            ).encode()
            self._send(200, response, {"Content-Type": "application/json"})
        elif self.path == "/api/users/0/items/ATTACH01/file":
            form = parse_qs(body.decode())
            if "md5" in form:
                response = json.dumps(
                    {
                        "url": type(self).upload_url_override
                        or f"http://127.0.0.1:{self.server.server_port}/api/local/uploads/UPLOAD01",
                        "contentType": "multipart/form-data; boundary=ZOTEROBOUNDARY",
                        "prefix": '--ZOTEROBOUNDARY\r\nContent-Disposition: form-data; name="file"; filename="paper-mono.pdf"\r\nContent-Type: application/pdf\r\n\r\n',
                        "suffix": "\r\n--ZOTEROBOUNDARY--\r\n",
                        "uploadKey": "UPLOAD01",
                    }
                ).encode()
                self._send(200, response, {"Content-Type": "application/json"})
            else:
                self._send(204)
        elif self.path == "/api/local/uploads/UPLOAD01":
            type(self).uploaded_bytes = body
            self._send(201)
        else:
            self._send(404, b"not found")

    def do_DELETE(self):
        type(self).requests.append((self.path, dict(self.headers), b""))
        self._send(204)


class ZoteroImportTests(unittest.TestCase):
    def setUp(self):
        ZoteroStubHandler.remembered = True
        ZoteroStubHandler.created_items = []
        ZoteroStubHandler.uploaded_bytes = b""
        ZoteroStubHandler.requests = []
        ZoteroStubHandler.upload_url_override = None
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), ZoteroStubHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.output_dir = tempfile.TemporaryDirectory()
        self.output_path = Path(self.output_dir.name).resolve()
        self.pdf = self.output_path / "paper-mono.pdf"
        self.pdf.write_bytes(b"%PDF-1.4\ntranslated text\n%%EOF\n")
        self.output_root_patch = patch.object(zotero, "OUTPUT_ROOT", self.output_path)
        self.output_root_patch.start()

    def tearDown(self):
        self.output_root_patch.stop()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.output_dir.cleanup()

    def test_selects_requested_variant(self):
        items = [{"source": "paper.pdf", "mono": "m.pdf", "dual": "d.pdf"}]
        self.assertEqual(
            select_translation_files(items, "dual"),
            [{"source": "paper.pdf", "path": "d.pdf"}],
        )
        with self.assertRaises(ZoteroError):
            select_translation_files(items, "unknown")

    def test_imports_selected_pdf_as_stored_zotero_attachment(self):
        client = ZoteroClient(f"http://127.0.0.1:{self.server.server_port}")
        result = client.import_pdfs(
            [{"source": "paper.pdf", "mono": str(self.pdf), "dual": None}], "mono"
        )
        self.assertEqual(result["imported"], [("paper.pdf", "ATTACH01")])
        self.assertFalse(result["failed"])
        item = ZoteroStubHandler.created_items[0]
        self.assertEqual(item["itemType"], "attachment")
        self.assertEqual(item["linkMode"], "imported_file")
        self.assertEqual(item["contentType"], "application/pdf")
        self.assertIn({"tag": "单语译文"}, item["tags"])
        self.assertIn(b"%PDF-1.4", ZoteroStubHandler.uploaded_bytes)
        self.assertTrue(
            ZoteroStubHandler.uploaded_bytes.endswith(b"--ZOTEROBOUNDARY--\r\n")
        )

    def test_one_time_authorization_stops_before_writing(self):
        ZoteroStubHandler.remembered = False
        client = ZoteroClient(f"http://127.0.0.1:{self.server.server_port}")
        with self.assertRaisesRegex(ZoteroError, "始终允许"):
            client.import_pdfs(
                [{"source": "paper.pdf", "mono": str(self.pdf), "dual": None}], "mono"
            )
        self.assertFalse(ZoteroStubHandler.created_items)
        self.assertFalse(
            any(
                path == "/api/users/0/items"
                for path, _, _ in ZoteroStubHandler.requests
            )
        )

    def test_rejects_upload_url_outside_zotero_endpoint_and_cleans_attachment(self):
        ZoteroStubHandler.upload_url_override = (
            "http://127.0.0.1:9/api/local/uploads/UPLOAD01"
        )
        client = ZoteroClient(f"http://127.0.0.1:{self.server.server_port}")
        result = client.import_pdfs(
            [{"source": "paper.pdf", "mono": str(self.pdf), "dual": None}], "mono"
        )
        self.assertFalse(result["imported"])
        self.assertIn("非本机上传地址", result["failed"][0][1])
        self.assertFalse(ZoteroStubHandler.uploaded_bytes)
        self.assertTrue(
            any(
                method == "/api/users/0/items/ATTACH01"
                for method, _, _ in ZoteroStubHandler.requests
            )
        )


if __name__ == "__main__":
    unittest.main()
