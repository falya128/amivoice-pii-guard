"""手法が漏らした個人情報を、その区間で認識されたトークンと一緒に一覧にする。

使い方：python scripts/leaks.py --engine a-general --cond clean16 [--data heldout] [--method M2] [--theta 0.7]
漏れたトークンは信頼度と一緒に [角かっこ] で示す。
"""
import argparse
import json
from collections import Counter

from piiguard.detect import DEFAULT_THETA, METHODS
from piiguard.evaluate import assign, estimate_offset, is_content, is_informative
from piiguard.paths import DATASETS, asr_dir, labels_dir
from piiguard.tokens import load_tokens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="a-general")
    ap.add_argument("--data", choices=DATASETS, default="calls", help="dataset under data/")
    ap.add_argument("--cond", default="clean16")
    ap.add_argument("--method", choices=list(METHODS), default="M2")
    ap.add_argument("--theta", type=float, default=DEFAULT_THETA)
    args = ap.parse_args()

    engine = args.engine.lstrip("-")
    by_type = Counter()
    for f in sorted(asr_dir(engine, args.data, args.cond).glob("*.json")):
        lab = json.loads((labels_dir(args.data) / f"{f.stem}.json").read_text(encoding="utf-8"))
        toks = load_tokens(json.loads(f.read_text(encoding="utf-8")))
        segs = lab["segments"]
        seg_of = assign(toks, segs, estimate_offset(toks, segs))
        masked = METHODS[args.method](toks, theta=args.theta)
        for si, s in enumerate(segs):
            if s["kind"] != "pii":
                continue
            inside = [t for t, k in zip(toks, seg_of) if k == si and is_content(t)]
            leaked = [t for t in inside if t.i not in masked and is_informative(t, s)]
            if not leaked:
                continue
            by_type[s["type"]] += 1
            shown = " ".join(f"[{t.written}:{t.conf:.2f}]" if t in leaked else
                             ("＊" if t.i in masked else t.written) for t in inside)
            ctx = "".join(t.written for t in toks[max(0, inside[0].i - 6):inside[0].i])
            print(f"{f.stem} {s['type']:<10} style={s.get('style', ''):<10} gold={s['text']}")
            print(f"    ...{ctx} | {shown}")
    print(f"\nleaks by type ({args.method}, {args.cond}): {dict(by_type)}")


if __name__ == "__main__":
    main()
