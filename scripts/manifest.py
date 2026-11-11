"""データセットのすべての WAV の sha256 を記録する（または照合する）。

WAV はリポジトリに入れていない（入れているのはラベルと認識結果だけ）。また TTS の
出力はエンジンのバージョンと OS の音声に依存する。この一覧は、コミットした認識結果が
どの音声から作られたかを記録するので、作り直したものをこれと照合できる。

使い方：
  python scripts/manifest.py [--data heldout]            data/<data>/audio_sha256.json を書き出す
  python scripts/manifest.py [--data heldout] --check    ディスクの WAV をそれと照合する
"""
import argparse
import hashlib
import json
import sys

from piiguard.paths import DATASETS, data_dir

CONDS = ("clean16", "tel8", "tel8_snr10", "tel8_snr5")


def hashes(data: str) -> dict:
    out = {}
    for cond in CONDS:
        wavs = sorted((data_dir(data) / cond).glob("*.wav"))
        if wavs:
            out[cond] = {w.stem: hashlib.sha256(w.read_bytes()).hexdigest() for w in wavs}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=DATASETS, default="calls", help="dataset under data/")
    ap.add_argument("--check", action="store_true", help="compare instead of writing")
    args = ap.parse_args()
    path = data_dir(args.data) / "audio_sha256.json"
    now = hashes(args.data)
    if not args.check:
        path.write_text(json.dumps(now, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"{sum(len(v) for v in now.values())} WAVs -> {path}")
        return
    if not path.exists():
        sys.exit(f"no manifest at {path}")
    ref = json.loads(path.read_text(encoding="utf-8"))
    bad = 0
    for cond in sorted(set(ref) | set(now)):
        r, n = ref.get(cond, {}), now.get(cond, {})
        missing = sorted(set(r) - set(n))
        extra = sorted(set(n) - set(r))
        differ = sorted(k for k in set(r) & set(n) if r[k] != n[k])
        bad += len(missing) + len(extra) + len(differ)
        status = "same" if not (missing or extra or differ) else \
            f"differ {differ or '-'} missing {missing or '-'} extra {extra or '-'}"
        print(f"{cond:<11}{len(n):4d} WAVs  {status}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
