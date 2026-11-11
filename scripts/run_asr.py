"""1つの条件を AmiVoice（ログなしのエンドポイント）でまとめて認識する。済んだファイルは飛ばす。

使い方：
  python scripts/run_asr.py --engine a-general --cond clean16 [--data heldout] [--ids ...] [--dry-run]
  python scripts/run_asr.py --engine a-general --wav-dir out/masked/a-general/tel8/M2_gapfill_guard-context_on_clean16 \
      --out-name tel8__M2_gapfill_guard-context_on_clean16
出力：out/asr/<engine>/<cond | heldout_<cond> | out-name>/<id>.json
認識済みのファイルは飛ばす：認識し直すには、その結果を消す。
"""
import argparse
import json
import time
from pathlib import Path

from piiguard.amivoice import SYNC_MAX_BYTES, load_appkey, normalize_engine, recognize
from piiguard.audio import duration_s
from piiguard.paths import DATASETS, ROOT, asr_name, data_dir


def rel(p: Path) -> str:
    """結果のメタデータに書くパス：リポジトリの中ならリポジトリからの相対パスで、
    どの OS でも「/」を使う。"""
    p = p.resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="a-general")
    ap.add_argument("--data", choices=DATASETS, default="calls", help="dataset under data/ (with --cond)")
    src_arg = ap.add_mutually_exclusive_group(required=True)
    src_arg.add_argument("--cond", help="data/<data>/<cond>/*.wav")
    src_arg.add_argument("--wav-dir", type=Path, help="alternative input directory (needs --out-name)")
    ap.add_argument("--out-name", help="output subdir name (default: cond, or <data>_<cond>)")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.wav_dir and not args.out_name:
        ap.error("--wav-dir needs --out-name")

    engine = normalize_engine(args.engine)
    src = args.wav_dir or data_dir(args.data) / args.cond
    name = args.out_name or asr_name(args.data, args.cond)
    out = ROOT / "out" / "asr" / engine.lstrip("-") / name
    wavs = sorted(src.glob("*.wav"))
    if args.ids:
        wavs = [w for w in wavs if w.stem in args.ids]
    todo = [w for w in wavs if not (out / f"{w.stem}.json").exists()]
    minutes = sum(duration_s(w) for w in todo) / 60
    print(f"{engine} {name}: {len(todo)}/{len(wavs)} to do, {minutes:.1f} min of audio")
    too_big = [w.name for w in todo if w.stat().st_size > SYNC_MAX_BYTES]
    if too_big:
        print(f"  over the sync API limit ({SYNC_MAX_BYTES:,} bytes), will fail: {' '.join(too_big)}")
    if args.dry_run or not todo:
        return

    appkey = load_appkey()
    out.mkdir(parents=True, exist_ok=True)
    errors = 0
    for w in todo:
        t0 = time.time()
        try:
            res = recognize(w, engine, appkey)
        except Exception as e:  # ネットワーク・HTTP のエラー：続けて、後でやり直す
            print(f"  {w.stem}: request failed: {e}")
            errors += 1
            continue
        if res.get("code"):
            print(f"  {w.stem}: API error code={res['code']} {res.get('message')}")
            errors += 1
            continue
        res["_meta"] = {"wav": rel(w), "engine": engine,
                        "audio_s": round(duration_s(w), 2), "elapsed_s": round(time.time() - t0, 2)}
        (out / f"{w.stem}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        print(f"  {w.stem}: ok ({res['_meta']['elapsed_s']}s)")
    print(f"done, {errors} errors")


if __name__ == "__main__":
    main()
