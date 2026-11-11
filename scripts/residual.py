"""マスクした音声をもう一度文字起こしして、個人情報がどれだけ残るかを採点する（マスクの結果を音声認識で確かめる）。

もう一度文字起こしした結果で、個人情報の区間に情報を持つトークン（数字、英字、数字の読み、
正解の文字列の一部）があれば、その区間を *残った* と数える。音声認識がまったく聞き取らなく
なった区間は *除去* と数える：それが音声マスクの目的なので、分母に残す
（聞き取れなかった区間を分けて示す scripts/evaluate.py とは違う）。

同じ条件のマスクしていない認識も同じように採点して基準にするので、表にはマスクする前と後で
何を取り出せたかが示される。

使い方：
  python scripts/residual.py --engine a-general --cond clean16 --name tel8__M2_gapfill_guard-context_on_clean16
    --cond  基準：out/asr/<engine>/<cond>/（--data heldout なら heldout_<cond>）
    --name  マスクした音声をもう一度文字起こしした結果：out/asr/<engine>/<name>/
out/eval/residual__<engine>__<name>.json を書き出す
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from piiguard import freeze
from piiguard.evaluate import assign, estimate_offset, is_content, is_informative, wilson
from piiguard.paths import DATASETS, ROOT, asr_dir, labels_dir
from piiguard.tokens import load_tokens


def score_dir(src: Path, labels: Path, ids: list[str] | None = None) -> tuple[Counter, list, list[str]]:
    c, examples, seen = Counter(), [], []
    for f in sorted(src.glob("*.json")):
        if ids is not None and f.stem not in ids:
            continue
        seen.append(f.stem)
        toks = load_tokens(json.loads(f.read_text(encoding="utf-8")))
        segs = json.loads((labels / f"{f.stem}.json")
                          .read_text(encoding="utf-8"))["segments"]
        seg_of = assign(toks, segs, estimate_offset(toks, segs))
        by_seg: dict[int, list] = {}
        for t, si in zip(toks, seg_of):
            if si is not None and is_content(t):
                by_seg.setdefault(si, []).append(t)
        for si, s in enumerate(segs):
            if s["kind"] != "pii":
                continue
            typ = s["type"]
            c[f"total:{typ}"] += 1
            left = [t.written for t in by_seg.get(si, []) if is_informative(t, s)]
            if not by_seg.get(si):
                c[f"silent:{typ}"] += 1
            if left:
                c[f"residual:{typ}"] += 1
                examples.append((f.stem, typ, s["text"], " ".join(left)))
    return c, examples, seen


def rate(c: Counter, typ: str | None = None) -> tuple[float, int]:
    keys = [k.split(":")[1] for k in c if k.startswith("total:")] if typ is None else [typ]
    n = sum(c[f"total:{k}"] for k in keys)
    r = sum(c[f"residual:{k}"] for k in keys)
    return (r / n if n else float("nan")), n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="a-general")
    ap.add_argument("--data", choices=DATASETS, default="calls", help="dataset under data/")
    ap.add_argument("--cond", required=True, help="unmasked baseline recognition dir name")
    ap.add_argument("--name", required=True, help="re-recognized masked audio dir name")
    ap.add_argument("--examples", type=int, default=10)
    args = ap.parse_args()

    engine = args.engine.lstrip("-")
    rules = freeze.check(args.data)
    masked_dir = ROOT / "out" / "asr" / engine / args.name
    mc, mex, ids = score_dir(masked_dir, labels_dir(args.data))
    if not ids:
        sys.exit(f"no results in {masked_dir}")
    bc, _, bids = score_dir(asr_dir(engine, args.data, args.cond), labels_dir(args.data), ids)
    if len(bids) != len(ids):
        print(f"warning: baseline has {len(bids)}/{len(ids)} of the masked calls")

    types = sorted({k.split(":")[1] for k in mc if k.startswith("total:")})
    print(f"{engine}: {args.name} vs {args.cond}, {len(ids)} calls")
    print(f"{'type':<10}{'n':>5}{'before':>9}{'after':>9}{'(n)':>5}{'95% CI':>13}{'silent':>9}")
    for t in types + [None]:
        b, n = rate(bc, t)
        a, _ = rate(mc, t)
        n_left = round(a * n) if n else 0
        lo, hi = wilson(n_left, n)
        sil = (sum(mc[k] for k in mc if k.startswith("silent:")) if t is None else mc[f"silent:{t}"])
        print(f"{t or 'ALL':<10}{n:>5}{b:9.1%}{a:9.1%}{n_left:5d}{f'{lo:.1%}-{hi:.1%}':>13}"
              f"{sil / n if n else float('nan'):9.1%}")
    print("""
  before / after  PII spans with an informative token in the transcript, before masking and
                  after re-recognizing the masked audio ((n) and 95% CI are for after)
  silent          spans not recognized at all after masking (counted as removed)""")
    for cid, typ, text, left in mex[:args.examples]:
        print(f"  residual {cid} {typ:<10}{text}  ->  {left}")

    out = ROOT / "out" / "eval" / f"residual__{engine}__{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "engine": engine, "data": args.data, "cond": args.cond, "name": args.name, "n_calls": len(ids),
        "before": {t: rate(bc, t)[0] for t in types} | {"ALL": rate(bc)[0]},
        "after": {t: rate(mc, t)[0] for t in types} | {"ALL": rate(mc)[0]},
        "after_ci95": {t or "ALL": wilson(round(rate(mc, t)[0] * rate(mc, t)[1]), rate(mc, t)[1])
                       for t in types + [None]},
        "counts_after": dict(mc), "examples": mex, "rules": rules,
    }, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
