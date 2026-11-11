"""scripts/report.py のテスト：結果の節の Markdown の表。

実行：python -m unittest discover -s tests
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "report", Path(__file__).resolve().parents[1] / "scripts" / "report.py")
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)


def summary(n_leaked: int, n: int = 100, unrec: int = 0) -> dict:
    return {"pii_leak": n_leaked / n, "n_leaked": n_leaked, "pii_leak_ci95": [0.01, 0.1],
            "pii_leak_written": n_leaked / n, "n_leaked_written": n_leaked,
            "pii_leak_with_unrecognized": (n_leaked + unrec) / (n + unrec), "pii_token_recall": 0.9,
            "overmask_token": 0.0, "overmask_nonpii_numbers": 0.0,
            "by_type": {"phone": {"recall": 0.75, "n": 4, "unrecognized": 1}},
            "n_pii": n, "n_unrecognized": unrec}


def write(d: Path, name: str, obj: dict) -> None:
    (d / name).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ev = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_results_are_marked(self):
        md = report.report(self.ev, "heldout", ["a-general"])
        self.assertIn("（未）", md)
        self.assertNotIn("Hybrid と E2E", md)  # エンジンは1つだけ

    def test_numbers_and_frozen_marker(self):
        frozen = {"state": "frozen", "changed": []}
        write(self.ev, "a-general__heldout_tel8.json",
              {"n_calls": 24, "summary": {"M2": summary(3), "M1": summary(40)}, "paired": {}, "rules": frozen})
        write(self.ev, "a-general__heldout_clean16.json",
              {"n_calls": 24, "summary": {"M2": summary(5)}, "paired": {},
               "rules": {"state": "modified", "changed": ["detect.py"]}})
        md = report.report(self.ev, "heldout", ["a-general"])
        self.assertIn("| tel8 | 24 | 100 / 0 | 3.0%（3）1.0%–10.0% |", md)
        self.assertIn("| clean16 ⚠ |", md)       # 固定していない：主な結果としては使わない
        self.assertNotIn("| tel8 ⚠", md)
        self.assertIn("25.0%（1/4） 聞き取れず1", md)  # 種類ごと：漏れた件数は再現率から

    def test_leakw_and_overmasking_per_method(self):
        m3 = summary(2) | {"overmask_token": 0.1, "overmask_nonpii_numbers": 0.25}
        write(self.ev, "a-general__heldout_tel8.json",
              {"n_calls": 24, "summary": {"M2ns": summary(4), "M3": m3}, "paired": {},
               "rules": {"state": "frozen"}})
        md = report.report(self.ev, "heldout", ["a-general"])
        self.assertIn("と過剰マスク（PII でない単語 / PII でない数字）", md)
        self.assertIn("| M3 | （未） | 2.0%（2）、10.0% / 25.0% |", md)
        self.assertIn("| M2ns | （未） | 4.0%（4）、0.0% / 0.0% |", md)

    def test_review_adds_to_written_leaks(self):
        frozen = {"state": "frozen"}
        for e in ("a-general", "a2-ja-general"):
            write(self.ev, f"{e}__heldout_tel8.json",
                  {"n_calls": 24, "summary": {"M2": summary(3)}, "paired": {}, "rules": frozen})
        write(self.ev, "review__a2-ja-general__heldout_tel8__M2.json",
              {"n_leaked_written_auto": 3, "n_leaked_review": 2, "pii_leak_written_reviewed": 0.05,
               "pii_leak_written_reviewed_ci95": [0.02, 0.11], "rules": frozen})
        md = report.report(self.ev, "heldout", ["a-general", "a2-ja-general"])
        self.assertIn("5.0%（3+2）2.0%–11.0%", md)
        # Hybrid は確認がまだ：（未）
        self.assertIn("| tel8 | 3.0%（3/100） | （未） | 3.0%（3/100） | 5.0%（3+2）2.0%–11.0% |", md)

    def test_development_set_is_never_marked(self):
        write(self.ev, "a-general__tel8.json",
              {"n_calls": 48, "summary": {"M2": summary(3)}, "paired": {}, "rules": {"state": "modified"}})
        self.assertNotIn("⚠", report.report(self.ev, "calls", ["a-general"]))

    def test_partial_runs_are_flagged(self):
        # E2E は開発用データの半分の通話だけを認識した
        n = report.n_expected("calls")
        write(self.ev, "a2-ja-general__clean16.json",
              {"n_calls": n // 2, "summary": {"M2": summary(3)}, "paired": {}, "rules": {}})
        write(self.ev, "a-general__clean16.json",
              {"n_calls": n, "summary": {"M2": summary(3)}, "paired": {}, "rules": {}})
        md = report.report(self.ev, "calls", ["a-general", "a2-ja-general"])
        self.assertIn(f"一部の通話だけの結果**：clean16 {n // 2}/{n}通話", md)
        self.assertIn(f"{n // 2}/{n}通話のみ", md)
        self.assertEqual(md.count("一部の通話だけの結果"), 1)  # Hybrid はすべての通話がある

    def test_audio_rows_follow_the_specs(self):
        write(self.ev, "mask__a2-ja-general__heldout_tel8__M2_gapfill_guard-context_on_clean16.json",
              {"n_pii_spans": 50, "pii_speech_left": 0.02, "spans_speech_left_100ms": 5,
               "spans_speech_left_100ms_ci95": [0.04, 0.2], "nonpii_speech_suppressed": 0.01,
               "rules": {"state": "frozen"}})
        write(self.ev, "residual__a2-ja-general__heldout_tel8__M2_gapfill_guard-context_on_clean16.json",
              {"before": {"ALL": 0.9}, "after": {"ALL": 0.04}, "after_ci95": {"ALL": [0.01, 0.13]},
               "counts_after": {"total:phone": 30, "total:name": 20, "residual:phone": 2},
               "rules": {"state": "frozen"}})
        md = report.report(self.ev, "heldout", ["a2-ja-general"])
        self.assertIn("| tel8 | M2 context | 2.0% | 5/50（4.0%–20.0%） | 1.0% | 90.0% | 4.0%（2/50）1.0%–13.0% |", md)
        self.assertNotIn("M0 off", md)  # E2E：もう一度文字起こしするのは M2 context だけ


if __name__ == "__main__":
    unittest.main()
