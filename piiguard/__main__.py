"""CLI：通話の録音に含まれる個人情報を、文字起こしと音声の両方でマスクする。

  python -m piiguard call.wav [--engine a-general] [--method M2] [--out out/cli]
  python -m piiguard call.wav --from-json result.json     # 保存した AmiVoice の結果を使い回す

書き出すもの
  <out>/<name>.masked.txt   個人情報を＊＊＊に置き換えた文字起こし。この端末の外に出すなら
                            このファイルだが、マスクの仕方は完全ではない（README）
  <out>/<name>.masked.wav   個人情報の音声をビープ音か無音にしたもの
  <out>/raw/<name>.json     --keep-raw のときだけ：マスクしていない認識結果（個人情報を含む。
                            <out> 自体にはマスクしたファイルだけが入るよう、分けて置く）

終了コード：0 は完了。3 は書き出したが、後に何もマスクしていない個人情報のキーワードが
ある（「check:」の行。値がまだ音声に残っているかもしれない）。パイプラインがそのような
通話を確かめずに先へ渡さないため。1 か 2 はエラー（何も書き出さない）。

認識には AmiVoice のログなしのエンドポイント（AmiVoice は音声を保存しない）と同期 HTTP
インターフェースを使う。1ファイル最大 16 MB（16 kHz で約8.7分）。
ステレオのファイルはモノラルにまとめ、マスクした WAV もモノラルになる。

--guard（既定：context）は、個人情報のキーワードの後10秒以内で音声認識が語を出さなかった
音声も抑える：認識されなかった個人情報は文字起こしでは見つけられないが、
音声には残っている。
"""
import argparse
import json
import sys
import wave
from pathlib import Path

from .amivoice import normalize_engine
from .audio import read_wav, write_wav
from .detect import DEFAULT_THETA, METHODS
from .mask_audio import GUARDS
from .pipeline import DEFAULT_OFFSET, MaskError, guess_engine, mask_call, recognize_mono  # noqa: F401

EXIT_CHECK = 3  # 書き出したが、後に何もマスクしていない個人情報のキーワードがある


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m piiguard", description=__doc__.split("\n\n")[0])
    ap.add_argument("wav", type=Path, help="16-bit PCM WAV (8 or 16 kHz)")
    ap.add_argument("--engine", help="a-general (Hybrid, default) or a2-ja-general (E2E); "
                    "with --from-json, guessed from the result when omitted")
    ap.add_argument("--method", choices=list(METHODS), default="M2")
    ap.add_argument("--theta", type=float, default=DEFAULT_THETA, help="confidence threshold for M3")
    ap.add_argument("--mode", choices=["token", "gapfill"], default="gapfill")
    ap.add_argument("--guard", choices=GUARDS, default="context",
                    help="also suppress unrecognized audio: after PII keywords (context), everywhere (all)")
    ap.add_argument("--fill", choices=["beep", "mute"], default="beep")
    ap.add_argument("--offset", type=int, help="recognizer-minus-audio ms (default: per engine)")
    ap.add_argument("--from-json", type=Path, help="use this saved recognition result instead of calling the API")
    ap.add_argument("--out", type=Path, default=Path("out/cli"))
    ap.add_argument("--keep-raw", action="store_true",
                    help="also save the unmasked recognition result (contains PII) to <out>/raw/")
    args = ap.parse_args()

    engine = normalize_engine(args.engine or "a-general").lstrip("-")
    stem = args.wav.stem
    # （有料の）リクエストの前に WAV を確かめる。--keep-raw の結果は、マスクする処理が
    # 失敗しても残るようリクエストの直後に保存する
    try:
        x, sr = read_wav(args.wav)
        if args.from_json:
            # utf-8-sig：Windows で保存した JSON の先頭の BOM を読み飛ばす
            res = json.loads(args.from_json.read_text(encoding="utf-8-sig"))
        else:
            res = recognize_mono(args.wav, engine)
            if args.keep_raw:
                raw = args.out / "raw" / f"{stem}.json"
                raw.parent.mkdir(parents=True, exist_ok=True)
                raw.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
                print(f"recognition result (unmasked, contains PII) -> {raw}")
    except (OSError, ValueError, EOFError, wave.Error) as e:  # wave.Error：WAV でない・壊れたファイル
        sys.exit(f"error: {e}")
    try:
        m = mask_call(x, sr, res, engine=None if (args.from_json and args.engine is None) else engine,
                      method=args.method, theta=args.theta, mode=args.mode, guard=args.guard,
                      fill=args.fill, offset=args.offset, saved=bool(args.from_json))
    except MaskError as e:
        sys.exit(f"error: {e}")

    args.out.mkdir(parents=True, exist_ok=True)
    txt, wav = args.out / f"{stem}.masked.txt", args.out / f"{stem}.masked.wav"
    if txt.exists() or wav.exists():
        # 出力はファイル名だけで名付けるので、別のフォルダの同じ名前の録音
        # （または前回の実行）の出力は置き換わる
        print(f"note: replacing existing {stem}.masked.* in {args.out}")
    txt.write_text(m.text + "\n", encoding="utf-8")
    write_wav(wav, m.audio, sr)

    secs = sum(b - a for a, b in m.intervals) / 1000
    print(f"{stem}: {len(m.masked)}/{len(m.tokens)} tokens masked, {len(m.intervals)} audio intervals "
          f"({secs:.1f}s) [{m.engine}, {args.method}, {args.mode}, guard {args.guard}, offset {m.offset} ms]")
    print(f"  -> {txt}, {wav}")
    for c in m.checks:
        print(f"  check: \"{c.word}\" at {c.start_ms / 1000:.1f}s is followed by nothing masked "
              "(the value may not have been recognized; listen to the audio there)")
    if m.checks:
        print(f"exit status {EXIT_CHECK}: {len(m.checks)} place(s) to check before passing these files on")
        sys.exit(EXIT_CHECK)


if __name__ == "__main__":
    main()
