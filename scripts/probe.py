"""WAV を AmiVoice の同期 HTTP API（ログなしのエンドポイント）に送り、トークンを書き出す。

使い方：python scripts/probe.py [--engine a2-ja-general] [--log] wav [wav ...]
生の JSON は out/probe/<engine>/<wavname>.json に保存する。
"""
import argparse
import json
from pathlib import Path

from piiguard.amivoice import load_appkey, normalize_engine, recognize
from piiguard.paths import ROOT


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("wavs", nargs="+", type=Path)
    p.add_argument("--engine", default="a-general", help="e.g. a-general, a2-ja-general (leading - optional)")
    p.add_argument("--log", action="store_true", help="use logging endpoint (audio kept by AmiVoice)")
    args = p.parse_args()
    engine = normalize_engine(args.engine)

    appkey = load_appkey()
    outdir = ROOT / "out" / "probe" / engine.lstrip("-")
    outdir.mkdir(parents=True, exist_ok=True)

    for wav in args.wavs:
        res = recognize(wav, engine, appkey, log=args.log, timeout=120)
        (outdir / f"{wav.stem}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n=== {wav.name} [{engine}] ===")
        if res.get("code"):
            print(f"ERROR code={res['code']} message={res.get('message')}")
            continue
        print(f"text: {res.get('text')}")
        print(f"{'written':<14}{'spoken':<16}{'conf':>6}{'start':>7}{'end':>7}")
        for seg in res.get("results", []):
            for t in seg.get("tokens", []):
                print(
                    f"{t.get('written', ''):<14}{t.get('spoken', '-'):<16}"
                    f"{t.get('confidence', 0):>6.2f}{t.get('starttime', -1):>7}{t.get('endtime', -1):>7}"
                )


if __name__ == "__main__":
    main()
