"""Web UI：要約できるのはサーバーが作ったマスクしたテキストだけで、「check:」の箇所を
確かめるまでは要約できない。ネットワークは使わない：要約の呼び出しまでは届かない。"""
import unittest

from piiguard import webui
from piiguard.pipeline import MaskError


class SummaryGate(unittest.TestCase):
    def setUp(self):
        webui.RESULTS.clear()

    def test_unknown_id_is_refused(self):
        # ページからサーバーに任意の（マスクしていない）テキストを送らせることはできない
        with self.assertRaises(MaskError):
            webui.do_summarize({"id": "nope", "text": "電話番号は09012345678"})

    def test_checks_need_confirmation(self):
        webui.RESULTS["a"] = {"text": "電話番号を＊＊＊", "checks": [{"word": "電話番号", "t": 1.0}]}
        with self.assertRaises(PermissionError):
            webui.do_summarize({"id": "a"})
        with self.assertRaises(PermissionError):
            webui.do_summarize({"id": "a", "confirmed": False})

    def test_unknown_sample_is_refused(self):
        # サンプルのパスは一覧からだけ取る（「../」でほかのフォルダには行けない）
        with self.assertRaises(MaskError):
            webui.do_mask({"sample": {"engine": "a-general", "cond": "../out", "id": "call_001"}}, False)

    def test_upload_without_result_needs_allow_api(self):
        import base64
        import tempfile
        from pathlib import Path

        import numpy as np

        from piiguard.audio import write_wav
        p = Path(tempfile.mkdtemp()) / "c.wav"
        write_wav(p, np.zeros(1600, dtype=np.float32), 16000)
        with self.assertRaises(MaskError):
            webui.do_mask({"wav": base64.b64encode(p.read_bytes()).decode()}, allow_api=False)

    def test_wav_is_checked_before_paid_request(self):
        # 16ビットでない WAV は、AmiVoice に送る（課金される）前に断る（CLI と同じ順番）
        import base64
        import io
        import wave
        from unittest import mock

        from piiguard import pipeline
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(3)
            w.setframerate(16000)
            w.writeframes(b"\0" * 3 * 1600)
        with mock.patch.object(pipeline, "recognize") as rec, \
                mock.patch.object(pipeline, "load_appkey", return_value="dummy"):
            with self.assertRaises(ValueError):
                webui.do_mask({"wav": base64.b64encode(buf.getvalue()).decode()}, allow_api=True)
        rec.assert_not_called()

    def test_uploaded_json_with_bom_is_read(self):
        # Windows で保存した認識結果の JSON は先頭に BOM が付くことがある
        import base64
        import json
        import tempfile
        from pathlib import Path

        import numpy as np

        from piiguard.audio import write_wav
        p = Path(tempfile.mkdtemp()) / "c.wav"
        write_wav(p, np.zeros(16000, dtype=np.float32), 16000)
        res = {"results": [{"tokens": [{"written": "はい", "spoken": "はい", "confidence": 1.0,
                                        "starttime": 100, "endtime": 300}]}]}
        js = b"\xef\xbb\xbf" + json.dumps(res).encode("utf-8")
        out = webui.do_mask({"wav": base64.b64encode(p.read_bytes()).decode(),
                             "json": base64.b64encode(js).decode()}, allow_api=False)
        self.assertEqual(out["text"], "はい")


class OtherSitesAreRefused(unittest.TestCase):
    """ブラウザで開いたほかのサイトから、このサーバーを呼べないこと（DNS リバインディング、
    ほかのサイトのフォームや fetch）。実際にサーバーを立てて確かめる。ネットワークは 127.0.0.1 だけ。"""

    @classmethod
    def setUpClass(cls):
        import threading
        from http.server import ThreadingHTTPServer
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), webui.Handler)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def req(self, method, path, host=None, ctype=None, body=b""):
        import http.client
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.putrequest(method, path, skip_host=True)
        c.putheader("Host", host or f"127.0.0.1:{self.port}")
        if ctype:
            c.putheader("Content-Type", ctype)
        c.putheader("Content-Length", str(len(body)))
        c.endheaders(body)
        r = c.getresponse()
        r.read()
        c.close()
        return r.status

    def test_own_page_works(self):
        self.assertEqual(self.req("GET", "/"), 200)
        self.assertEqual(self.req("GET", "/", host=f"localhost:{self.port}"), 200)

    def test_other_host_is_refused(self):
        self.assertEqual(self.req("GET", "/api/samples", host=f"evil.example:{self.port}"), 403)
        self.assertEqual(self.req("POST", "/api/mask", host=f"evil.example:{self.port}",
                                  ctype="application/json", body=b"{}"), 403)

    def test_port_80_host_without_port(self):
        # 80番では、ブラウザは Host からポートを省く。ほかのポートでは省いたものを断る
        self.assertIsNone(webui.request_problem("127.0.0.1", None, 80, False))
        self.assertIsNone(webui.request_problem("localhost", None, 80, False))
        self.assertIsNotNone(webui.request_problem("127.0.0.1", None, 8765, False))
        self.assertIsNotNone(webui.request_problem("evil.example", None, 80, False))

    def test_post_needs_json_content_type(self):
        # ブラウザが問い合わせなしで送れる text/plain などは断る
        self.assertEqual(self.req("POST", "/api/mask", ctype="text/plain", body=b"{}"), 403)
        self.assertEqual(self.req("POST", "/api/mask", body=b"{}"), 403)
        # JSON なら中身の検査まで進む（ここでは wav がないので 400）
        self.assertEqual(self.req("POST", "/api/mask", ctype="application/json; charset=utf-8", body=b"{}"), 400)

    def test_not_a_wav_is_a_bad_request(self):
        import base64
        import json
        body = json.dumps({"wav": base64.b64encode(b"not a wav").decode(), "json": base64.b64encode(b"{}").decode()})
        self.assertEqual(self.req("POST", "/api/mask", ctype="application/json", body=body.encode()), 400)

    def test_bad_content_length_is_a_bad_request(self):
        import http.client
        for value in ("-1", "abc"):
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            c.putrequest("POST", "/api/mask")
            c.putheader("Content-Type", "application/json")
            c.putheader("Content-Length", value)
            c.endheaders()
            r = c.getresponse()
            r.read()
            c.close()
            self.assertEqual(r.status, 400, value)

    def test_not_an_amivoice_result_is_a_bad_request(self):
        import base64
        import io
        import json
        import wave
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\0\0" * 1600)
        body = json.dumps({"wav": base64.b64encode(buf.getvalue()).decode(),
                           "json": base64.b64encode(b"[]").decode()})
        self.assertEqual(self.req("POST", "/api/mask", ctype="application/json", body=body.encode()), 400)

    def test_missing_appkey_is_reported(self):
        # --allow-api で鍵がないと、応答なしで接続が切れていた（SystemExit）
        import base64
        import io
        import json
        import os
        import tempfile
        import wave
        from pathlib import Path
        from unittest import mock
        from piiguard import amivoice
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\0\0" * 1600)
        tmp = Path(tempfile.mkdtemp())
        env = {k: v for k, v in os.environ.items() if k != "AMIVOICE_APPKEY"}
        body = json.dumps({"wav": base64.b64encode(buf.getvalue()).decode()}).encode()
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(Path, "cwd", return_value=tmp), \
                mock.patch.object(amivoice, "ROOT", tmp), mock.patch.object(webui.Handler, "allow_api", True):
            self.assertEqual(self.req("POST", "/api/mask", ctype="application/json", body=body), 400)


if __name__ == "__main__":
    unittest.main()
