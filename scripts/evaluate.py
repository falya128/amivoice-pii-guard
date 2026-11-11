"""認識した通話で M0〜M3 を採点する。

使い方：python scripts/evaluate.py --engine a-general --cond clean16 [--data heldout] [--methods M2 M3]
                                  [--theta 0.7] [--show call_001]
out/eval/<engine>__<cond | heldout_<cond>>.json を書き出し、まとめの表を表示し、続けて
対応のある比較（2つの手法の片方だけが漏らした区間、正確な McNemar 検定の p 値）を表示する。
"""
import argparse
import json
import sys
from collections import Counter

from piiguard import freeze
from piiguard.detect import DEFAULT_THETA, METHODS
from piiguard.evaluate import assign, estimate_offset, leaked_spans, mcnemar_exact, score_call, summarize, wilson
from piiguard.paths import DATASETS, ROOT, asr_dir, asr_name, labels_dir
from piiguard.tokens import load_tokens, render

# 対応のある比較：それぞれ、1つ前の手法に要素を1つ足したもの
PAIRS = [("M1", "M2ns"), ("M2ns", "M2"), ("M2", "M3")]
PAIR_MEANING = {"M1->M2ns": "per-type context rules", "M2ns->M2": "spoken", "M2->M3": "confidence"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="a-general")
    ap.add_argument("--data", choices=DATASETS, default="calls", help="dataset under data/")
    ap.add_argument("--cond", default="clean16")
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("--theta", type=float, default=DEFAULT_THETA)
    ap.add_argument("--show", nargs="*", default=[], help="print masked text for these ids")
    args = ap.parse_args()

    engine = args.engine.lstrip("-")
    rules = freeze.check(args.data)
    name = asr_name(args.data, args.cond)
    src = asr_dir(engine, args.data, args.cond)
    files = sorted(src.glob("*.json"))
    if not files:
        sys.exit(f"no results in {src}")

    totals = {m: Counter() for m in args.methods}
    leaked = {m: set() for m in args.methods}  # 対応のある比較のための（通話, 区間の番号）
    offsets = {}
    for f in files:
        res = json.loads(f.read_text(encoding="utf-8"))
        lab = json.loads((labels_dir(args.data) / f"{f.stem}.json").read_text(encoding="utf-8"))
        toks = load_tokens(res)
        segs = lab["segments"]
        off = estimate_offset(toks, segs)
        offsets[f.stem] = off
        seg_of = assign(toks, segs, off)
        for m in args.methods:
            masked = METHODS[m](toks, theta=args.theta)
            totals[m].update(score_call(toks, segs, seg_of, masked))
            leaked[m] |= {(f.stem, si) for si in leaked_spans(toks, segs, seg_of, masked)}
            if f.stem in args.show:
                print(f"--- {f.stem} {m}\n{render(toks, masked)}\n")

    summary = {m: summarize(totals[m]) for m in args.methods}
    n_spans = next(iter(summary.values()))["n_pii"]
    paired = {}
    for a, b in PAIRS:
        if a in leaked and b in leaked:
            only_a, only_b = len(leaked[a] - leaked[b]), len(leaked[b] - leaked[a])
            # 1通話の区間は声と録音を共有するが、McNemar 検定は独立とみなすので、
            # 不一致の区間がいくつの通話から来ているかを示す
            calls_a = len({cid for cid, _ in leaked[a] - leaked[b]})
            calls_b = len({cid for cid, _ in leaked[b] - leaked[a]})
            # 足した要素が救う区間の全区間に対する割合と、その95%信頼区間（上限は、
            # 有意差がなくても効果がどれだけ大きくありうるかを示す）
            paired[f"{a}->{b}"] = {"only_first_leaks": only_a, "only_second_leaks": only_b,
                                   "only_first_calls": calls_a, "only_second_calls": calls_b,
                                   "mcnemar_p": mcnemar_exact(only_a, only_b),
                                   "rescued_rate": only_a / n_spans if n_spans else float("nan"),
                                   "rescued_rate_ci95": wilson(only_a, n_spans)}
    # 一部だけの実行（一部の手法、別の theta）は別のファイルにするので、theta を
    # 振っても主な結果を上書きしない
    variant = ""
    if args.methods != list(METHODS) or args.theta != DEFAULT_THETA:
        variant = f"__{'-'.join(args.methods)}_theta{args.theta:g}"
    out = ROOT / "out" / "eval" / f"{engine}__{name}{variant}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"engine": engine, "data": args.data, "cond": args.cond, "n_calls": len(files),
                               "theta": args.theta, "offsets_ms": offsets, "summary": summary,
                               "paired": paired, "rules": rules},
                              ensure_ascii=False, indent=1), encoding="utf-8")

    first = next(iter(summary.values()))
    n_rec, n_unrec = first["n_pii"], first["n_unrecognized"]
    print(f"{engine} / {name}: {len(files)} calls, {n_rec + n_unrec} PII spans "
          f"({n_rec} recognized, {n_unrec} not), offset median {sorted(offsets.values())[len(offsets) // 2]} ms")
    types = sorted({t for s in summary.values() for t in s["by_type"]})
    print(f"{'':5}{'leak':>6}{'(n)':>6}{'95% CI':>13}{'leakW':>7}{'(n)':>5}{'+unrec':>8}{'tokRec':>8}"
          f"{'overTok':>8}{'overNum':>8}  " + " ".join(f"{t[:9]:>9}" for t in types))
    for m, s in summary.items():
        lo, hi = s["pii_leak_ci95"]
        print(f"{m:5}{s['pii_leak']:6.1%}{s['n_leaked']:6d}{f'{lo:.1%}-{hi:.1%}':>13}"
              f"{s['pii_leak_written']:7.1%}{s['n_leaked_written']:5d}"
              f"{s['pii_leak_with_unrecognized']:8.1%}{s['pii_token_recall']:8.1%}{s['overmask_token']:8.1%}"
              f"{s['overmask_nonpii_numbers']:8.1%}  "
              + " ".join(f"{s['by_type'].get(t, {}).get('recall', float('nan')):9.0%}" for t in types))
    print(f"""
  leak     recognized PII spans with an informative token left unmasked (n of {n_rec}), 95% CI (Wilson)
  leakW    the same judged from `written` alone (a token that only reads as a digit, "区/く",
           does not count): E2E has no `spoken`, so compare engines with this column
  +unrec   leak counting the {n_unrec} unrecognized spans as leaked: they are absent from the
           transcript, but still in the audio and never masked there
  tokRec   PII tokens masked;  overTok / overNum  non-PII tokens / non-PII numbers masked
  by type  recall (spans fully masked) per PII type""")
    if paired:
        print("\npaired (same spans): spans only the first / only the second method leaks [in how many calls],"
              f"\n  exact McNemar p, and the share of all {n_spans} spans the second method rescues (95% CI)."
              "\n  McNemar assumes independent spans; spans of one call share a voice, so read p with the call count")
        for k, v in paired.items():
            lo, hi = v["rescued_rate_ci95"]
            calls = f"[{v['only_first_calls']}/{v['only_second_calls']} calls]"
            print(f"  {k:10} {v['only_first_leaks']:4d} / {v['only_second_leaks']:<4d}{calls:>16} "
                  f"p={v['mcnemar_p']:<9.3g}rescued {v['rescued_rate']:5.1%} ({lo:.1%}-{hi:.1%})   ({PAIR_MEANING[k]})")
    print(f"\nrules: {rules['state']}" + (f" ({', '.join(rules['changed'])})" if rules["changed"] else ""))

if __name__ == "__main__":
    main()
