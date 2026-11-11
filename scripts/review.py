"""漏れの判定を人が確かめる：自動の判定では読めない漏れ（E2E の数字の同音の漢字
「例」＝0・「級」＝9、別の字で書いた名前「華子」＝花子、地名の表記ゆれ「桜ケ丘」＝桜丘）。

自動の判定（piiguard.evaluate.is_informative）は、`written` に読みのない語の読みを知らない。
そこで、自動の判定では守られた区間のうち、マスクせずに残った語があるものを一覧にし、
人が「文字起こしを読む人が、その語から値の一部を読み取れるか」を 1 / 0 で書き込む。
判定は `written` だけで行う（`leakW` と同じ基準。マスクした文字起こしに残るのは `written`）。

使い方：
  python scripts/review.py --engine a2-ja-general --data heldout --cond clean16 [--method M2] [--ask]
1回目は data/<data>/review/<engine>__<cond>__<method>.tsv に候補を書き出す。
「漏れ」の列に 1（漏れ）か 0（漏れでない）を書き込んでから、もう一度実行する。
--ask を付けると、判定のない行を1件ずつ画面に出して 1 / 0 を尋ね、答えるたびに保存する
（TSV を手で編集しなくてよい。途中でやめても、次は続きから尋ねる）。
すべて書き込まれていれば、自動の判定（leakW）に人が漏れとした区間を足したマスク漏れの割合を表示し、
out/eval/review__<engine>__<cond | heldout_<cond>>__<method>.json に書き出す。
もう一度候補を書き出すときは、書き込んだ判定を残す（同じ通話・区間・残った語のもの）。

判定の基準（docs/analysis-plan.md に事前に書いたもの）。残った語の、ふつうの読みで判断する。
区間に語が複数残ったときは、どれか1語でも 1 に当たれば 1（「違い ます 例」は「例」で 1）。
  1  次のどれかに当たる
     - 数字・英字：語全体の読みが、値に含まれる数字・英字の読み（の並び）と同じ
       （伸ばす音の有無は区別しない）。
       例：電話番号の「例」（れい＝0）、「級」（きゅう＝9）、「合志」（ごうし＝5 4）、
       会員ID の「慶野」（けいの＝K の）、電話番号の「丸」（まる＝0）
     - 名前・地名：語の読みが、値の名字・名前・地名の読みと同じか、それを含むか、
       清音と濁音の違いだけ。
       例：「華子」（花子）、「桜」（さくら）、「桜ケ丘」（桜丘）、「異動」（伊藤）
  0  どれにも当たらない（言い直し、相づち、値と関係のない語）。
     例：会員ID の「次」「全員」、名前の「シャドー」（佐藤）
     - 読みの一部だけが値と合う語は 0（自動の判定と同じく、語全体で見る）。
       例：電話番号の「霊園」（れい＋えん）、「マルナカ」、会員ID の「慶応」（けい＋おう）、
       名前の「祈れ」（いの＝井上の一部）、「い た」（伊藤の「い」）
     - 英字は読みが同じときだけ 1。清音と濁音の違いは認めない。
       例：「ちい」（G は じー）、「手」（T は てぃー）
     - メールのドメインの区切り（「example」「ドット」「JP」「COM」と、その読み「コム」など）も 0
       （このデータのドメインは例示用の共通のもので、自動の判定も数えない）。
  迷うときは 1 にする（安全側）。
"""
import argparse
import csv
import json
import sys

from piiguard import freeze
from piiguard.detect import DEFAULT_THETA, METHODS, katakana_to_hiragana
from piiguard.evaluate import (NONCONTENT, UNINFORMATIVE, _by_segment, assign, estimate_offset,
                               is_informative, wilson)
from piiguard.paths import DATASETS, ROOT, asr_dir, asr_name, data_dir, labels_dir
from piiguard.tokens import load_tokens

# 値を明かしようのない語：これだけが残った区間は候補にしない（言い直し・あいさつ）
NEVER_INFORMATIVE = {"違い", "ます", "違う", "すいません", "すみません", "どうぞ", "大丈夫"}
COLUMNS = ["通話", "区間", "種類", "正解", "文字起こし（［］はマスクした語）", "残った語", "漏れ", "メモ"]


def never_informative(w: str) -> bool:
    """値を明かしようのない語か：上の語と、自動の判定が内容語としない言いよどみ・助詞
    （evaluate.NONCONTENT：「あ」「えー」「の」など）。カタカナで書かれたもの（E2E の「ア」）も同じ。"""
    return any(v in NEVER_INFORMATIVE or v in NONCONTENT for v in (w, katakana_to_hiragana(w)))


def candidates(engine: str, data: str, cond: str, method: str, theta: float):
    """（候補の行、PII 区間の数、自動の判定で漏れた区間の数、聞き取れなかった区間の数）。"""
    rows, n_pii, n_auto, n_unrec = [], 0, 0, 0
    files = sorted(asr_dir(engine, data, cond).glob("*.json"))
    if not files:
        sys.exit(f"no results in {asr_dir(engine, data, cond)}")
    for f in files:
        toks = load_tokens(json.loads(f.read_text(encoding="utf-8")))
        segs = json.loads((labels_dir(data) / f"{f.stem}.json").read_text(encoding="utf-8"))["segments"]
        seg_of = assign(toks, segs, estimate_offset(toks, segs))
        masked = METHODS[method](toks, theta=theta)
        by_seg = _by_segment(toks, seg_of)
        for si, s in enumerate(segs):
            if s["kind"] != "pii":
                continue
            ts = by_seg.get(si, [])
            if not ts:
                n_unrec += 1
                continue
            n_pii += 1
            if any(t.i not in masked and is_informative(t, s, use_spoken=False) for t in ts):
                n_auto += 1
                continue
            left = [t.written for t in ts if t.i not in masked and t.written not in UNINFORMATIVE]
            if not left or all(never_informative(w) for w in left):
                continue
            shown = " ".join(f"［{t.written}］" if t.i in masked else t.written for t in ts)
            rows.append({"通話": f.stem, "区間": str(si), "種類": s["type"], "正解": s["text"],
                         "文字起こし（［］はマスクした語）": shown, "残った語": " ".join(left), "漏れ": "", "メモ": ""})
    return rows, n_pii, n_auto, n_unrec, len(files)


def save(sheet, rows: list[dict]) -> None:
    sheet.parent.mkdir(parents=True, exist_ok=True)
    with sheet.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, COLUMNS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def ask(rows: list[dict], on_answer, read=input) -> None:
    """判定のない行を1件ずつ見せて 1 / 0 を尋ねる。答えるたびに on_answer() を呼ぶ（保存）。
    s で飛ばし、q でやめる。"""
    todo = [r for r in rows if r["漏れ"] not in {"0", "1"}]
    for n, r in enumerate(todo, 1):
        print(f"\n[{n}/{len(todo)}] {r['通話']} 区間{r['区間']}  種類：{r['種類']}")
        print(f"  正解      ：{r['正解']}")
        print(f"  文字起こし：{r['文字起こし（［］はマスクした語）']}")
        print(f"  残った語  ：{r['残った語']}")
        while True:
            a = read("  値の一部を読み取れる？ 1=漏れ 0=漏れでない s=飛ばす q=やめる > ").strip().lower()
            if a in {"0", "1", "s", "q"}:
                break
            print("  1・0・s・q のどれかを入れてください")
        if a == "q":
            return
        if a == "s":
            continue
        r["漏れ"] = a
        memo = read("  メモ（なければ Enter）> ").strip()
        if memo:
            r["メモ"] = memo
        on_answer()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="a-general")
    ap.add_argument("--data", choices=DATASETS, default="calls", help="dataset under data/")
    ap.add_argument("--cond", default="clean16")
    ap.add_argument("--method", choices=list(METHODS), default="M2")
    ap.add_argument("--theta", type=float, default=DEFAULT_THETA)
    ap.add_argument("--ask", action="store_true", help="ask for each unjudged row in the terminal")
    args = ap.parse_args()

    engine = args.engine.lstrip("-")
    rules = freeze.check(args.data)
    name = asr_name(args.data, args.cond)
    rows, n_pii, n_auto, n_unrec, n_calls = candidates(engine, args.data, args.cond, args.method, args.theta)

    sheet = data_dir(args.data) / "review" / f"{engine}__{args.cond}__{args.method}.tsv"
    key = lambda r: (r["通話"], r["区間"], r["残った語"])
    old = {}
    if sheet.exists():
        # utf-8-sig：エディタが先頭に BOM を付けて保存しても読めるように
        with sheet.open(encoding="utf-8-sig", newline="") as fh:
            old = {key(r): r for r in csv.DictReader(fh, delimiter="\t")}
    for r in rows:
        if key(r) in old:
            r["漏れ"], r["メモ"] = (old[key(r)].get("漏れ") or "").strip(), old[key(r)].get("メモ") or ""
    dropped = len(set(old) - {key(r) for r in rows})
    save(sheet, rows)
    if args.ask:
        ask(rows, lambda: save(sheet, rows))

    bad = [r for r in rows if r["漏れ"] not in {"0", "1"}]
    print(f"{engine} / {name} {args.method}: {n_calls} calls, {n_pii} recognized PII spans, "
          f"auto leakW {n_auto}, candidates for review {len(rows)}"
          + (f" (dropped {dropped} old rows that are no longer candidates)" if dropped else ""))
    print(f"  sheet -> {sheet.relative_to(ROOT)}")
    if bad:
        print(f"  {len(bad)} rows have no judgment yet: run again with --ask, "
              "or write 1 (leak) or 0 (no leak) in 「漏れ」 and run again")
        return

    k = sum(r["漏れ"] == "1" for r in rows)
    total = n_auto + k
    lo, hi = wilson(total, n_pii)
    rate_unrec = (total + n_unrec) / (n_pii + n_unrec) if n_pii + n_unrec else float("nan")
    print(f"  leakW + review: {total}/{n_pii} = {total / n_pii:.1%} ({lo:.1%}-{hi:.1%}); "
          f"auto {n_auto} + review {k}; +unrec {rate_unrec:.1%}")
    by_type = {}
    for r in rows:
        if r["漏れ"] == "1":
            by_type[r["種類"]] = by_type.get(r["種類"], 0) + 1
    out = ROOT / "out" / "eval" / f"review__{engine}__{name}__{args.method}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "engine": engine, "data": args.data, "cond": args.cond, "method": args.method, "theta": args.theta,
        "n_calls": n_calls, "n_pii": n_pii, "n_unrecognized": n_unrec,
        "n_leaked_written_auto": n_auto, "n_leaked_review": k, "review_by_type": by_type,
        "n_leaked_written_reviewed": total, "pii_leak_written_reviewed": total / n_pii,
        "pii_leak_written_reviewed_ci95": [lo, hi], "pii_leak_written_reviewed_with_unrecognized": rate_unrec,
        "sheet": sheet.relative_to(ROOT).as_posix(), "rules": rules,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  summary -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
