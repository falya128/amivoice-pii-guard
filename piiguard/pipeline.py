"""1通話をマスクする：認識結果＋音声 → マスクした文字起こし、マスクした音声、確認が必要な箇所。

CLI（`python -m piiguard`）とローカルの Web UI（`python -m piiguard.webui`）で共有し、
どちらもまったく同じようにマスクする。
"""
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .amivoice import check_size, load_appkey, recognize
from .audio import read_wav, wav_info, write_wav
from .detect import DEFAULT_THETA, METHODS, unmasked_contexts
from .mask_audio import apply, intervals, merge, unheard
from .tokens import Token, load_tokens, render

# 音声認識の時刻 − 音声の時刻（ミリ秒）。Hybrid：開発用データの条件ごとの中央値で −60〜−100 ミリ秒で、
# マスクの pad で覆える。E2E：予備調査（短いクリップ6本）で 400〜450 ミリ秒、
# 開発用データの中央値で 310〜350 ミリ秒。この差ではマスクの仕方はほとんど変わらない。
DEFAULT_OFFSET = {"a-general": 0, "a2-ja-general": 400}
# 保存した結果には、WAV の終わりからこれだけ後ろの語があってよい（E2E のタイムスタンプは約0.3秒遅れる）
FROM_JSON_SLACK_MS = 1000


class MaskError(ValueError):
    """何も書き出してはいけない（何も認識されなかった、または別の録音の結果）。"""


@dataclass
class Check:
    word: str
    start_ms: int


@dataclass
class Masked:
    tokens: list[Token]
    masked: set[int]
    intervals: list[tuple[int, int]]
    text: str  # 個人情報を＊＊＊に置き換えた文字起こし
    audio: np.ndarray  # マスクしたモノラルのサンプル
    checks: list[Check]  # 後に何もマスクしていない個人情報のキーワード
    engine: str
    offset: int


def recognize_mono(wav: Path, engine: str, note=print) -> dict:
    """ファイルをそのまま認識する。複数のチャンネルがあればモノラルにまとめて認識する
    （AmiVoice のログなしのエンドポイント。有料）。"""
    _, ch, _ = wav_info(wav)
    if ch == 1:
        check_size(wav)  # 鍵を求めたり何かを送ったりする前に
        return recognize(wav, engine, load_appkey())
    note(f"note: {wav.name} has {ch} channels; recognizing and masking a mono mix")
    x, sr = read_wav(wav)
    with tempfile.TemporaryDirectory() as tmp:  # リクエストの直後に消える
        mono = Path(tmp) / wav.name
        write_wav(mono, x, sr)
        check_size(mono)
        return recognize(mono, engine, load_appkey())


def guess_engine(toks: list[Token]) -> str:
    """保存した結果のエンジン：E2E は `spoken` の読みをまったく出さず、Hybrid は必ず出す。"""
    return "a2-ja-general" if toks and all(t.spoken is None for t in toks) else "a-general"


def mask_call(x: np.ndarray, sr: int, result: dict, engine: str | None = None, method: str = "M2",
              theta: float = DEFAULT_THETA, mode: str = "gapfill", guard: str = "context",
              fill: str = "beep", offset: int | None = None, saved: bool = False,
              warn=print) -> Masked:
    """1通話をマスクする。`engine` が None なら結果から推定する。`saved`：結果はこの音声から
    今作ったものではない（--from-json、アップロードした JSON）ので、音声に合うか確かめる。"""
    if not isinstance(result, dict):
        raise MaskError("the recognition result is not a JSON object (an AmiVoice response); no output written")
    if result.get("code"):
        raise MaskError(f"AmiVoice error code={result['code']}: {result.get('message')}")
    try:
        toks = load_tokens(result)
    except (AttributeError, TypeError, ValueError) as e:  # 形の違う JSON。トレースバックにしない
        raise MaskError(f"the recognition result is not in the AmiVoice format ({e}); no output written") from e
    if not toks:
        # 何もマスクしないと、入力がそのまま「masked」の名前で書き出されてしまう
        raise MaskError("nothing was recognized, so nothing can be masked; no output written")
    total_ms = len(x) * 1000 // sr
    guessed = guess_engine(toks)
    if saved:
        # 別の録音の結果だと、何の知らせもなく違う場所をマスクしてしまう
        last = max(t.end for t in toks)
        if last > total_ms + FROM_JSON_SLACK_MS:
            raise MaskError(f"the result has words up to {last / 1000:.1f}s, but the audio is "
                            f"{total_ms / 1000:.1f}s long; is it the result of this recording? No output written")
        if engine is not None and engine != guessed:
            warn(f"warning: --engine {engine}, but the result looks like {guessed} "
                 "(the timing offset follows --engine)")
    if engine is None:
        engine = guessed
    masked = METHODS[method](toks, theta=theta)
    off = offset if offset is not None else DEFAULT_OFFSET.get(engine, 0)
    ivs = merge(intervals(toks, masked, mode=mode, offset=off)
                + unheard(toks, guard, total_ms=total_ms, offset=off))
    checks = [Check(toks[j].written, toks[j].start) for j in unmasked_contexts(toks, masked)]
    return Masked(toks, masked, ivs, render(toks, masked), apply(x, sr, ivs, fill=fill),
                  checks, engine, off)
