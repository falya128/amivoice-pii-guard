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


if __name__ == "__main__":
    unittest.main()
