"""マスクしたトークンを音声の区間に直し、ビープ音か無音にする。

intervals()  マスクしたトークンの音声
unheard()    安全側に倒す保険：音声認識が語を出さなかった音声。認識されなかった
             個人情報は文字起こしでは見つけられず、唯一の手がかりは認識された語の
             間のすき間になる。抑えて失うのは、どのみち書き起こされなかった音声だけ。
"""
import numpy as np

from .detect import pii_keywords
from .tokens import Token, is_punct

GUARDS = ("off", "context", "all")
GUARD_MIN_GAP = 300  # すき間とみなす、認識された語がない長さ（ミリ秒）
GUARD_WINDOW = 10000  # 個人情報のキーワードの後、すき間を抑える範囲（ミリ秒。「context」）


def merge(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged = []
    for a, b in sorted(ivs):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def intervals(tokens: list[Token], masked: set[int], mode: str = "gapfill", pad: int = 60,
              max_ext: int = 1200, offset: int = 0) -> list[tuple[int, int]]:
    """抑える音声の区間（ミリ秒）。

    token    マスクしたひと続きごとに [最初の start − pad, 最後の end + pad]
    gapfill  ひと続きを、隣のマスクしていないトークンまで広げる（左右それぞれ最大
             max_ext ミリ秒）。トークンの間で音声認識が落とした音声（例：読み上げた
             英字1文字）も抑えるため
    offset   音声認識の時刻 − 音声の時刻（E2E のタイムスタンプは約0.3秒遅れる）
    """
    out = []
    n = len(tokens)
    i = 0
    while i < n:
        if tokens[i].i not in masked:
            i += 1
            continue
        j = i
        while j + 1 < n and tokens[j + 1].i in masked:
            j += 1
        a, b = tokens[i].start - pad, tokens[j].end + pad
        if mode == "gapfill":
            prev_end = tokens[i - 1].end if i > 0 else 0
            next_start = tokens[j + 1].start if j + 1 < n else tokens[j].end + max_ext
            a = min(a, max(prev_end, tokens[i].start - max_ext))
            b = max(b, min(next_start, tokens[j].end + max_ext))
        out.append((max(0, a - offset), b - offset))
        i = j + 1
    return merge(out)


def unheard(tokens: list[Token], guard: str = "context", total_ms: int | None = None,
            min_gap: int = GUARD_MIN_GAP, window: int = GUARD_WINDOW, offset: int = 0) -> list[tuple[int, int]]:
    """認識された語がない音声の区間（ミリ秒）。これも抑える。

    context  個人情報のキーワード（「電話番号」「お名前」…）の後 `window` ミリ秒以内に
             始まるすき間：音声認識が聞き逃した答え
    all      すべてのすき間。最初の語の前と最後の語の後も含む（total_ms が要る）：
             書き起こされた音声だけを残す
    off      なし
    """
    if guard == "off":
        return []
    words = [t for t in tokens if not is_punct(t)]
    edges = [(a.end, b.start) for a, b in zip(words, words[1:])]
    if guard == "all":
        edges = [(0, words[0].start if words else total_ms or 0)] + edges
        if words and total_ms is not None:
            edges.append((words[-1].end, total_ms + offset))
    gaps = [(a, b) for a, b in edges if b - a >= min_gap]
    if guard == "context":
        kw = [tokens[j] for j in pii_keywords(tokens)]
        gaps = [(a, b) for a, b in gaps if any(k.start <= a <= k.end + window for k in kw)]
    return merge([(max(0, a - offset), b - offset) for a, b in gaps])


def apply(x: np.ndarray, sr: int, ivs: list[tuple[int, int]], fill: str = "beep",
          freq: float = 1000.0, level_db: float = -20.0, fade_ms: int = 5) -> np.ndarray:
    y = x.copy()
    fade = max(1, int(sr * fade_ms / 1000))
    for a, b in ivs:
        s, e = max(0, int(a * sr / 1000)), min(len(y), int(b * sr / 1000))
        if e <= s:
            continue
        if fill == "beep":
            t = np.arange(e - s) / sr
            tone = (10 ** (level_db / 20)) * np.sin(2 * np.pi * freq * t)
            env = np.ones(e - s)
            k = min(fade, (e - s) // 2)
            if k:
                env[:k] = np.linspace(0, 1, k)
                env[-k:] = np.linspace(1, 0, k)
            y[s:e] = (tone * env).astype(y.dtype)
        else:
            y[s:e] = 0
    return y


def coverage(ivs: list[tuple[int, int]], a: int, b: int) -> float:
    """[a, b) のうち区間で覆われている割合。"""
    if b <= a:
        return 1.0
    cov = sum(max(0, min(b, e) - max(a, s)) for s, e in ivs)
    return min(1.0, cov / (b - a))
