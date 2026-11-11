"""1つの手法でマスクした WAV を書き出し、正解の個人情報の音声をどれだけ覆えたかを示す。

使い方：
  python scripts/mask_audio.py --engine a-general --cond tel8_snr10 --method M2 [--mode gapfill]
      [--data heldout] [--offset 0|dev|oracle|<ms>] [--audio-cond clean16] [--guard context]
出力：out/masked/<engine>/<cond | heldout_<cond>>/<method>_<mode>_guard-<guard>[_on_<audio-cond>]/<id>.wav
      と _meta.json（設定：offset、theta、fill はフォルダ名に入っていない）、
      および out/eval/mask__<engine>__<cond>__<フォルダ名>.json（覆えた割合、設定、ルールの状態）
もう一度の文字起こしは次のとおり：
  python scripts/run_asr.py --engine a-general --wav-dir out/masked/... --out-name <cond>__<method>_<mode>_guard-<guard>[_on_<audio-cond>]

--audio-cond は、--cond の認識から求めた区間を別の条件の音声に当てる（時刻はどの条件でも
同じ）。雑音ありの条件から求めた区間で clean16 をマスクしてもう一度文字起こしすると、よく聞こえる
聞き手にとって個人情報が消えたかを問うことになる。雑音ありのマスクした音声をもう一度文字起こしすると、
雑音のせいで音声認識が聞き逃した区間も消えたものとして数える。

--guard は、認識された語がない音声も抑える（piiguard.mask_audio.unheard）：
  off      マスクしたトークンだけ
  context  加えて、個人情報のキーワードの後10秒以内の300ミリ秒以上のすき間（既定。テスト用データの評価で使う方法）
  all      加えて、300ミリ秒以上のすべてのすき間：書き起こされた音声だけを残す

オフセット（音声認識の時刻 − 音声の時刻。E2E のタイムスタンプは約0.3秒遅れる）：
  <ms>    固定値
  dev     開発用の2通話（call_001、call_002）で、同じエンジン・条件で推定した中央値を
          すべての通話に当てる：実際の運用でも使える。その条件をこのエンジンで認識していなければ、
          ほかの条件を使う（時刻はどれも同じ）
  oracle  正解ラベルからファイルごとに推定：分析専用

覆えた割合は2通りで示す：正解の個人情報の区間全体に対してと、その区間のうち発話を
含むフレームに対して（区間内の間（ま）からは何も漏れない）。発話は clean16 の波形で
検出するので、劣化させた条件の雑音は発話に数えない。
"""
import argparse
import json
import sys
from statistics import median

import numpy as np

from piiguard import freeze
from piiguard.audio import read_wav, write_wav
from piiguard.detect import DEFAULT_THETA, METHODS
from piiguard.evaluate import estimate_offset, wilson
from piiguard.mask_audio import GUARDS, apply, coverage, intervals, merge, unheard
from piiguard.paths import DATASETS, DEV_IDS, ROOT, asr_dir, asr_name, data_dir, labels_dir
from piiguard.tokens import load_tokens

CONDS = ("clean16", "tel8", "tel8_snr10", "tel8_snr5")
FRAME_MS = 10
SPEECH_DB = -40.0  # フレームの RMS がこれ（dBFS）を超えれば発話。synth.py は -45 dB で切り詰める


def speech_frames(x: np.ndarray, sr: int) -> np.ndarray:
    n = sr * FRAME_MS // 1000
    k = len(x) // n
    rms = np.sqrt((x[: k * n].reshape(k, n) ** 2).mean(axis=1) + 1e-12)
    return 20 * np.log10(rms) > SPEECH_DB


def covered_frames(ivs: list[tuple[int, int]], n: int) -> np.ndarray:
    cov = np.zeros(n, dtype=bool)
    for a, b in ivs:
        cov[max(0, a // FRAME_MS): max(0, b // FRAME_MS)] = True
    return cov


def dev_offset(engine: str, cond: str) -> tuple[int, list[str]]:
    """`engine` で `cond` を認識した開発用の通話のオフセットの中央値と、それを求めた条件。
    どの条件も時刻は同じ（degrade.py）なので、開発用データの `cond` をこのエンジンで
    認識していなければ（E2E：認識したのは clean16 と tel8_snr10 だけ）、代わりに
    ほかの条件を使う。"""
    for conds in ([cond], [c for c in CONDS if c != cond]):
        offs, used = [], []
        for c in conds:
            for cid in DEV_IDS:
                f = asr_dir(engine, "calls", c) / f"{cid}.json"
                if f.exists():
                    lab = json.loads((labels_dir("calls") / f"{cid}.json").read_text(encoding="utf-8"))
                    offs.append(estimate_offset(load_tokens(json.loads(f.read_text(encoding="utf-8"))),
                                                lab["segments"]))
                    used.append(c)
        if offs:
            return int(median(offs)), sorted(set(used))
    sys.exit(f"--offset dev: no development calls recognized with {engine} in any condition")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="a-general")
    ap.add_argument("--data", choices=DATASETS, default="calls", help="dataset under data/")
    ap.add_argument("--cond", default="clean16")
    ap.add_argument("--method", choices=list(METHODS), default="M2")
    ap.add_argument("--mode", choices=["token", "gapfill"], default="gapfill")
    ap.add_argument("--fill", choices=["beep", "mute"], default="beep")
    ap.add_argument("--offset", default="0", help="ms, 'dev' or 'oracle' (see module docstring)")
    ap.add_argument("--theta", type=float, default=DEFAULT_THETA)
    ap.add_argument("--guard", choices=GUARDS, default="context", help="also suppress unrecognized audio (see above)")
    ap.add_argument("--audio-cond", help="mask this condition's audio instead of --cond's (e.g. clean16)")
    ap.add_argument("--no-write", action="store_true", help="report coverage only")
    args = ap.parse_args()

    engine = args.engine.lstrip("-")
    rules = freeze.check(args.data)
    audio_cond = args.audio_cond or args.cond
    src = asr_dir(engine, args.data, args.cond)
    out_name = (f"{args.method}_{args.mode}_guard-{args.guard}"
                + (f"_on_{audio_cond}" if audio_cond != args.cond else ""))
    out_dir = ROOT / "out" / "masked" / engine / asr_name(args.data, args.cond) / out_name
    fixed, offset_from = None, None
    if args.offset == "dev":
        fixed, offset_from = dev_offset(engine, args.cond)
        print(f"offset from development calls ({', '.join(offset_from)}): {fixed} ms")
    # フォルダ名からは、どの offset・theta・fill でマスクしたかがわからないので記録する
    settings = {"engine": engine, "data": args.data, "cond": args.cond, "audio_cond": audio_cond,
                "method": args.method, "mode": args.mode, "guard": args.guard, "fill": args.fill,
                "theta": args.theta, "offset": args.offset, "offset_ms": fixed, "offset_from": offset_from}
    meta_file = out_dir / "_meta.json"
    if not args.no_write and meta_file.exists():
        old = json.loads(meta_file.read_text(encoding="utf-8")).get("settings")
        if old != settings:
            print(f"note: replacing masks made with other settings in {out_dir.relative_to(ROOT)}: "
                  + ", ".join(f"{k} {old.get(k)} -> {v}" for k, v in settings.items() if old and old.get(k) != v)
                  + " (delete their re-recognition results before re-recognizing)")

    covs, full = [], 0
    sp_total = sp_left = 0          # 個人情報の発話のフレームと、そのうちマスクせずに残ったもの
    spans_left = 0                  # 発話が100ミリ秒以上残った個人情報の区間
    other_ms = other_masked_ms = 0  # 個人情報ではない区間（その長さ全体）
    other_sp = other_sp_masked = 0  # 個人情報ではない区間の中の発話のフレーム
    worst = []
    files = sorted(src.glob("*.json"))
    if not files:
        sys.exit(f"no results in {src}")
    for f in files:
        res = json.loads(f.read_text(encoding="utf-8"))
        lab = json.loads((labels_dir(args.data) / f"{f.stem}.json").read_text(encoding="utf-8"))
        toks = load_tokens(res)
        if args.offset == "oracle":
            off = estimate_offset(toks, lab["segments"])
        else:
            off = fixed if fixed is not None else int(args.offset)
        masked = METHODS[args.method](toks, theta=args.theta)
        x16, sr16 = read_wav(data_dir(args.data) / "clean16" / f"{f.stem}.wav")
        total_ms = len(x16) * 1000 // sr16
        ivs = merge(intervals(toks, masked, mode=args.mode, offset=off)
                    + unheard(toks, args.guard, total_ms=total_ms, offset=off))

        if not args.no_write:
            x, sr = read_wav(data_dir(args.data) / audio_cond / f"{f.stem}.wav")
            write_wav(out_dir / f"{f.stem}.wav", apply(x, sr, ivs, fill=args.fill), sr)

        speech = speech_frames(x16, sr16)
        cov = covered_frames(ivs, len(speech))
        for s in lab["segments"]:
            a, b = s["start_ms"], s["end_ms"]
            if s["kind"] != "pii":
                other_ms += b - a
                other_masked_ms += coverage(ivs, a, b) * (b - a)
                sp = speech[a // FRAME_MS: b // FRAME_MS]
                other_sp += int(sp.sum())
                other_sp_masked += int((sp & cov[a // FRAME_MS: b // FRAME_MS]).sum())
                continue
            c = coverage(ivs, a, b)
            covs.append(c)
            full += c >= 0.95
            sp = speech[a // FRAME_MS: b // FRAME_MS]
            left = int((sp & ~cov[a // FRAME_MS: b // FRAME_MS]).sum())
            sp_total += int(sp.sum())
            sp_left += left
            spans_left += left * FRAME_MS >= 100
            if left * FRAME_MS >= 100:
                worst.append((left * FRAME_MS, f.stem, s["type"], s["text"]))

    n = len(covs)
    print(f"{engine}/{asr_name(args.data, args.cond)} {args.method} {args.mode} guard={args.guard} "
          f"offset={args.offset}: {n} PII spans")
    print(f"  span coverage median {median(covs):.1%}, >=95% covered: {full}/{n} ({full / n:.1%})")
    print(f"  PII speech left unmasked: {sp_left / sp_total:.1%} of PII speech; "
          f"spans with >=100 ms of speech left: {spans_left}/{n} ({spans_left / n:.1%})")
    print(f"  non-PII suppressed: {other_masked_ms / 1000:.1f}s of {other_ms / 1000:.0f}s of segments "
          f"({other_masked_ms / other_ms:.1%}); speech only: {other_sp_masked / other_sp:.1%}")
    for ms, cid, typ, text in sorted(worst, reverse=True)[:10]:
        print(f"  speech left {ms:5d} ms  {cid} {typ:<10}{text}")

    # 音声の指標（残った個人情報の発話、マスクした個人情報ではない発話）と、設定とルールの状態
    record = {"settings": settings, "n_calls": len(files), "n_pii_spans": n,
              "span_coverage_median": median(covs), "spans_covered_95": full,
              "pii_speech_left": sp_left / sp_total, "spans_speech_left_100ms": spans_left,
              "spans_speech_left_100ms_ci95": wilson(spans_left, n),
              "nonpii_suppressed": other_masked_ms / other_ms, "nonpii_speech_suppressed": other_sp_masked / other_sp,
              "rules": rules}
    out = ROOT / "out" / "eval" / f"mask__{engine}__{asr_name(args.data, args.cond)}__{out_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  summary -> {out.relative_to(ROOT)}")
    if not args.no_write:
        meta_file.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  wavs -> {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
