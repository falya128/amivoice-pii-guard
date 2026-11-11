"""トークンのモデル。マスクのルール、音声マスク、評価で共有する。"""
from dataclasses import dataclass


@dataclass
class Token:
    i: int
    written: str
    spoken: str | None  # E2E のエンジンでは None
    conf: float
    start: int  # ミリ秒
    end: int  # ミリ秒


PUNCT = {"、", "。", "？", "！", "?", "!", ",", ".", " ", "　"}


def load_tokens(result: dict) -> list[Token]:
    out = []
    for seg in result.get("results", []):
        for t in seg.get("tokens", []):
            out.append(Token(len(out), t.get("written", ""), t.get("spoken"),
                             float(t.get("confidence", 0.0)),
                             int(t.get("starttime", 0)), int(t.get("endtime", 0))))
    return out


def is_punct(t: Token) -> bool:
    return t.written in PUNCT or t.spoken == "_"


def render(tokens: list[Token], masked: set[int], mark: str = "＊＊＊") -> str:
    """マスクしたトークンのひと続きを、それぞれ `mark` に置き換えた文字起こし。"""
    out, prev = [], False
    for t in tokens:
        if t.i in masked:
            if not prev:
                out.append(mark)
            prev = True
        else:
            out.append(t.written)
            prev = False
    return "".join(out)
