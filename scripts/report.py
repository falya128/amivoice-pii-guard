"""評価の結果を Markdown の結果表にまとめる。

ほかのスクリプトが out/eval/ に書き出す JSON だけを読み（何も計算し直さない）、
主な指標を表示する：
  1. 条件ごとの M2 の文字起こしのマスク漏れの割合（`leak`、件数、95%信頼区間）と `+unrec`
  2. 条件ごとの全手法のマスク漏れの割合（`leakW` と過剰マスクも）と、対応のある比較
  3. 個人情報の種類ごとの M2 のマスク漏れの割合（記述のみ：種類ごとの区間は少ない）
  4. Hybrid と E2E の比較。`leakW` で判定する
  1・4 には、人の確認を足した値（review.py の `leakW + review`）も並べる。確認がまだなら（未）
  5. 音声：マスクされずに残った個人情報の発話、100ミリ秒以上残った区間、マスクした
     個人情報ではない発話（mask_audio.py）、マスク後に読み取れた個人情報の割合（residual.py）
まだない結果は（未）と示す。固定していないルールで採点したテスト用データの結果には ⚠ を
付け、主な結果としては使わない。

使い方：python scripts/report.py [--data heldout] [--engines a-general a2-ja-general] [--out FILE]
"""
import argparse
import json
import sys
from pathlib import Path

from piiguard.paths import DATASETS, ROOT, asr_name, labels_dir

CONDS = ("clean16", "tel8", "tel8_snr10", "tel8_snr5")
METHOD_ORDER = ("M0", "M1", "M2ns", "M2", "M3")
PAIRS = ("M1->M2ns", "M2ns->M2", "M2->M3")
PAIR_MEANING = {"M1->M2ns": "文脈ルール", "M2ns->M2": "`spoken`", "M2->M3": "confidence"}
ENGINE_NAME = {"a-general": "Hybrid", "a2-ja-general": "E2E"}
# マスクした音声をもう一度文字起こしして確かめるもの：手法、guard
AUDIO_SPECS = {"a-general": (("M0", "off"), ("M2", "off"), ("M2", "context")),
               "a2-ja-general": (("M2", "context"),)}
AUDIO_CONDS = ("tel8", "tel8_snr10")
MISSING = "（未）"


def pct(x: float | None) -> str:
    return MISSING if x is None or x != x else f"{x:.1%}"


def ci(pair) -> str:
    return f"{pair[0]:.1%}–{pair[1]:.1%}"


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def warn(d: dict | None, data: str) -> str:
    """テスト用データの結果を固定していないルールで採点したときは ⚠。"""
    if d is None or data != "heldout":
        return ""
    return "" if d.get("rules", {}).get("state") == "frozen" else " ⚠"


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def eval_result(ev: Path, engine: str, data: str, cond: str) -> dict | None:
    return load(ev / f"{engine}__{asr_name(data, cond)}.json")


def review_result(ev: Path, engine: str, data: str, cond: str) -> dict | None:
    return load(ev / f"review__{engine}__{asr_name(data, cond)}__M2.json")


def review_cell(r: dict | None, data: str) -> str:
    """自動の `leakW` に、人が漏れとした区間を足した値。"""
    if not r:
        return MISSING
    return (f"{pct(r['pii_leak_written_reviewed'])}（{r['n_leaked_written_auto']}+{r['n_leaked_review']}）"
            f"{ci(r['pii_leak_written_reviewed_ci95'])}{warn(r, data)}")


def n_expected(data: str) -> int:
    """データセットの通話の数（ラベルがまだなければ0）。"""
    d = labels_dir(data)
    return len(list(d.glob("*.json"))) if d.exists() else 0


def calls_note(results: dict, data: str) -> str:
    """データセットの一部だけで採点した条件（例：一部の通話だけ認識した E2E）。"""
    total = n_expected(data)
    part = [f"{c} {d['n_calls']}/{total}通話" for c, d in results.items()
            if d and total and d.get("n_calls", total) < total]
    return f"**一部の通話だけの結果**：{'、'.join(part)}。全体の値として読まない。" if part else ""


def section_text(ev: Path, engine: str, data: str) -> str:
    res = {c: eval_result(ev, engine, data, c) for c in CONDS}
    out = [f"### {ENGINE_NAME.get(engine, engine)}（`{engine}`）：テキスト"]
    if note := calls_note(res, data):
        out += ["", note]

    rows = []
    for c in CONDS:
        d = res[c]
        s = d and d["summary"].get("M2")
        if not s:
            rows.append([c] + [MISSING] * 8)
            continue
        rows.append([c + warn(d, data), str(d["n_calls"]), f"{s['n_pii']} / {s['n_unrecognized']}",
                     f"{pct(s['pii_leak'])}（{s['n_leaked']}）{ci(s['pii_leak_ci95'])}",
                     pct(s["pii_leak_with_unrecognized"]),
                     f"{pct(s['pii_leak_written'])}（{s['n_leaked_written']}）",
                     review_cell(review_result(ev, engine, data, c), data),
                     pct(s["overmask_token"]), pct(s["overmask_nonpii_numbers"])])
    out += ["", "M2 のマスク漏れの割合（件数、95% 信頼区間）。leakW+review は自動の leakW に人が漏れとした区間を足したもの"
                "（自動＋人の件数）", "",
            table(["条件", "通話", "PII区間 聞き取れた/聞き取れず", "leak", "+unrec", "leakW", "leakW+review", "overTok",
                   "overNum"], rows)]

    rows = []
    for m in METHOD_ORDER:
        row = [m]
        for c in CONDS:
            s = res[c] and res[c]["summary"].get(m)
            row.append(f"{pct(s['pii_leak'])}（{s['n_leaked']}）" if s else MISSING)
        rows.append(row)
    out += ["", "手法ごとのマスク漏れの割合 `leak`（件数）", "", table(["手法"] + list(CONDS), rows)]

    # leakW では `spoken` の効果（M2ns→M2）が小さくなり、M3 は漏れと引き換えに過剰マスクが
    # 増える：どちらもこの表から読み取る
    rows = []
    for m in METHOD_ORDER:
        row = [m]
        for c in CONDS:
            s = res[c] and res[c]["summary"].get(m)
            row.append(f"{pct(s['pii_leak_written'])}（{s['n_leaked_written']}）、"
                       f"{pct(s['overmask_token'])} / {pct(s['overmask_nonpii_numbers'])}" if s else MISSING)
        rows.append(row)
    out += ["", "手法ごとの `leakW`（件数）と過剰マスク（PII でない単語 / PII でない数字）", "",
            table(["手法"] + list(CONDS), rows)]

    rows = []
    for p in PAIRS:
        row = [f"{p}（{PAIR_MEANING[p]}）"]
        for c in CONDS:
            v = res[c] and res[c].get("paired", {}).get(p)
            row.append(MISSING if not v else
                       f"{v['only_first_leaks']}/{v['only_second_leaks']}"
                       f"［{v['only_first_calls']}/{v['only_second_calls']}通話］"
                       f" p={v['mcnemar_p']:.3g}、救った {pct(v['rescued_rate'])}（{ci(v['rescued_rate_ci95'])}）")
        rows.append(row)
    out += ["", "対応のある比較：片方だけが漏らした区間（前/後）［何通話から］、McNemar の p、"
                "後の手法が救った区間の割合（95% 信頼区間）", "", table(["比較"] + list(CONDS), rows)]

    types = sorted({t for d in res.values() if d for t in d["summary"].get("M2", {}).get("by_type", {})})
    rows = []
    for t in types:
        row = [t]
        for c in CONDS:
            b = res[c] and res[c]["summary"].get("M2", {}).get("by_type", {}).get(t)
            if not b or not b["n"]:
                row.append(MISSING)
                continue
            k = round((1 - b["recall"]) * b["n"])
            row.append(f"{pct(1 - b['recall'])}（{k}/{b['n']}）" + (f" 聞き取れず{b['unrecognized']}" if b["unrecognized"] else ""))
        rows.append(row)
    if rows:
        out += ["", "M2 の種類別のマスク漏れの割合（記述のみ。種類ごとの区間が少ないので検定しない）", "",
                table(["種類"] + list(CONDS), rows)]
    return "\n".join(out)


def section_engines(ev: Path, engines: list[str], data: str) -> str:
    rows = []
    total = n_expected(data)
    for c in CONDS:
        row = [c]
        for e in engines:
            d = eval_result(ev, e, data, c)
            s = d and d["summary"].get("M2")
            part = f" {d['n_calls']}/{total}通話のみ" if d and total and d.get("n_calls", total) < total else ""
            row.append(f"{pct(s['pii_leak_written'])}（{s['n_leaked_written']}/{s['n_pii']}）{part}{warn(d, data)}"
                       if s else MISSING)
            row.append(review_cell(review_result(ev, e, data, c), data))
        rows.append(row)
    head = ["条件"] + [h for e in engines
                       for h in (f"{ENGINE_NAME.get(e, e)} M2 `leakW`", f"{ENGINE_NAME.get(e, e)} `leakW+review`")]
    return "\n".join(["### Hybrid と E2E（`leakW`。E2E には `spoken` がないので `leak` では比べない）", "",
                      table(head, rows)])


def section_audio(ev: Path, engine: str, data: str) -> str:
    rows = []
    for c in AUDIO_CONDS:
        name = asr_name(data, c)
        for m, g in AUDIO_SPECS.get(engine, AUDIO_SPECS["a-general"]):
            base = f"{m}_gapfill_guard-{g}"
            # 覆えた割合は区間をどの音声に当てるかによらないので、clean16 に当てたものと
            # --no-write の実行は同じ数値になる
            mk = load(ev / f"mask__{engine}__{name}__{base}_on_clean16.json") or load(ev / f"mask__{engine}__{name}__{base}.json")
            rs = load(ev / f"residual__{engine}__{name}__{base}_on_clean16.json")
            row = [c, f"{m} {g}"]
            total = n_expected(data)
            if mk:
                part = f"（{mk['n_calls']}/{total}通話のみ）" if total and mk.get("n_calls", total) < total else ""
                row += [pct(mk["pii_speech_left"]) + part + warn(mk, data),
                        f"{mk['spans_speech_left_100ms']}/{mk['n_pii_spans']}（{ci(mk['spans_speech_left_100ms_ci95'])}）",
                        pct(mk["nonpii_speech_suppressed"])]
            else:
                row += [MISSING] * 3
            if rs:
                ca = rs["counts_after"]
                n = sum(v for k, v in ca.items() if k.startswith("total:"))
                k = sum(v for k, v in ca.items() if k.startswith("residual:"))
                row += [pct(rs["before"]["ALL"]),
                        f"{pct(rs['after']['ALL'])}（{k}/{n}）{ci(rs['after_ci95']['ALL'])}{warn(rs, data)}"]
            else:
                row += [MISSING] * 2
            rows.append(row)
    head = ["条件", "手法・guard", "マスクされずに残ったPIIの発話", "100ms以上残った区間", "マスクしたPII以外の発話",
            "読み取れたPII マスク前", "読み取れたPII マスク後"]
    return "\n".join([f"### {ENGINE_NAME.get(engine, engine)}（`{engine}`）：音声（gapfill、区間は clean16 に適用）", "",
                      "読み取れたPIIは、マスクした音声をもう一度文字起こしして AmiVoice が文字にできた割合で、"
                      "人に聞こえる残りはこれより多いことがある（下限）。声が出ている部分をどれだけ覆えたかと必ず並べて読む。", "", table(head, rows)])


def report(ev: Path, data: str, engines: list[str]) -> str:
    parts = [f"## 結果の表（`{data}`、`scripts/report.py` で生成）"]
    for e in engines:
        parts.append(section_text(ev, e, data))
    if len(engines) > 1:
        parts.append(section_engines(ev, engines, data))
    for e in engines:
        parts.append(section_audio(ev, e, data))
    if data == "heldout":
        parts.append("⚠ は固定していないルールで出した数値。テスト用データでの結果として使わない。")
    return "\n\n".join(parts) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=DATASETS, default="heldout")
    ap.add_argument("--engines", nargs="*", default=["a-general", "a2-ja-general"])
    ap.add_argument("--eval-dir", type=Path, default=ROOT / "out" / "eval")
    ap.add_argument("--out", type=Path, help="write the Markdown here instead of printing it")
    args = ap.parse_args()
    md = report(args.eval_dir, args.data, args.engines)
    if args.out:
        args.out.write_text(md, encoding="utf-8")
        print(f"-> {args.out}")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(md)


if __name__ == "__main__":
    main()
