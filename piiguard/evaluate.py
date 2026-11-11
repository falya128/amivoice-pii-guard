"""認識したトークンを正解の区間に対応づけ、マスクの手法を採点する。

結果で使う用語：
  leak        認識された個人情報の区間で、情報を持つトークンがマスクせずに残ったもの（漏れ）
  unrecognized  認識されたトークンが1つもない個人情報の区間：文字起こしにはないので
              そこでは漏れようがないが、音声には残っていてマスクされることもない（聞き取れなかった区間）
"""
import math
import re
from collections import defaultdict

from .detect import DIGIT_SPOKEN, KANJI_DIGIT, KATAKANA_RE, ZEN2HAN, digit_substrings, katakana_to_hiragana
from .tokens import Token, is_punct

NONCONTENT = {"の", "は", "です", "が", "を", "と", "で", "えー", "えーと", "えっと", "あの", "あ",
              "すみません", "ちがいます", "違います", "いや", "-", "ー"}
# これらは単独で残っても値について何も明かさない（正解の文字列の一部なので、
# これがないと下の部分文字列の判定で漏れとみなされてしまう）。
UNINFORMATIVE = {"昭和", "平成", "令和", "年", "月", "日"}

# 判定だけで使う読み。マスクのルールと同じ読みの表だけで判定すると、マスクのルールが読めない数字は
# 判定でも見えず、見落としが漏れに数えられない（循環）。そこで判定はマスクのルールより広く読む。
# マスクのルール（detect.py）の表は変えない：手法を変えずに、採点だけを正す。
JUDGE_DIGIT_SPOKEN = DIGIT_SPOKEN | {"ごう": "5", "きゅー": "9"}
# 英字の読み（会員ID・メールを1文字ずつ言うときの読み方）
LETTER_SPOKEN = {
    "えー": "A", "えい": "A", "びー": "B", "しー": "C", "しい": "C", "でぃー": "D", "でー": "D",
    "いー": "E", "いい": "E", "えふ": "F", "じー": "G", "えいち": "H", "えっち": "H", "あい": "I",
    "じぇー": "J", "じぇい": "J", "けー": "K", "けい": "K", "える": "L", "えむ": "M", "えぬ": "N",
    "おー": "O", "ぴー": "P", "きゅー": "Q", "あーる": "R", "えす": "S", "てぃー": "T",
    "ゆー": "U", "ぶい": "V", "だぶりゅー": "W", "えっくす": "X", "わい": "Y", "ぜっと": "Z",
    # 伸ばす音を「ー」でなく母音で書いたもの（E2E はメールの A を「ええ」と書く）と、
    # 「あーる」の「ー」が落ちたもの（Hybrid の会員ID の「ある」＝R）
    "ええ": "A", "びい": "B", "でい": "D", "じい": "G", "ぴい": "P", "てぃ": "T", "てい": "T", "ある": "R",
}
READING_SEP = "の"  # 「く の」（9 の）、「けい の」（K の）：値の区切りの「の」は読み飛ばす


def _norm(s: str) -> str:
    return re.sub(r"[\s、。,.\-]", "", s.translate(ZEN2HAN)).upper()


def is_content(t: Token) -> bool:
    return not is_punct(t) and t.written not in NONCONTENT


def _golds(seg: dict) -> list[str]:
    return [_norm(seg["text"]), _norm(str(seg.get("value", "")))] + [_norm(a) for a in seg.get("alts", [])]


def _parse(reading: str, table: dict[str, str]) -> set[str]:
    """読みを、残らず `table` の読みに分ける分け方のすべてを、対応する文字の並びで返す。
    区切りの「の」は読み飛ばす（先頭は除く）。分けられなければ空。"""
    out: set[str] = set()

    def rec(i: int, acc: str) -> None:
        if i == len(reading):
            if acc:
                out.add(acc)
            return
        if acc and reading.startswith(READING_SEP, i):
            rec(i + len(READING_SEP), acc)
        for k, v in table.items():
            if reading.startswith(k, i):
                rec(i + len(k), acc + v)

    rec(0, "")
    return out


def _readings(t: Token, use_spoken: bool) -> list[str]:
    """トークンのかなの読み（ひらがな）：音声認識の `spoken`（Hybrid だけ）と、`written` が
    かなそのものならそれ（カタカナはひらがなにする。どのエンジンでも同じ）。"""
    cands = ([t.spoken] if use_spoken and t.spoken else []) + [katakana_to_hiragana(t.written)]
    return [r for r in dict.fromkeys(cands) if re.fullmatch(r"[ぁ-ゖー]+", r)]


def _katakana(s: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in s)


def _pieces(seg: dict) -> list[str]:
    """値を明かす文字列：正解の文字列・値・ラベルの別表記（名字、カナ）と、
    フルネームなら下の名前の漢字（ラベルの別表記にはないので、文字列から取る）。"""
    golds = _golds(seg)
    alts, text = seg.get("alts", []), seg["text"]
    if seg.get("type") == "email":
        # このデータのドメイン（例示用の「example.jp」など）は個人を明かさないので、
        # 値の文字列は「@」の前だけにする（_domain_only）
        golds = [g.partition("@")[0] for g in golds[:2]] + golds[2:]
    if seg.get("type") == "name" and alts and text.startswith(alts[0]) and len(text) > len(alts[0]):
        golds.append(_norm(text[len(alts[0]):]))
    return [g for g in golds if g]


def _domain_only(w: str, seg: dict) -> bool:
    """メールの区間で、この語がドメインの区切り（「example」「co」「jp」）を1つ以上そのまま
    書いたもの（「EXAMPLE」「JP」「CO.JP」「EXAMPLE.JP」）で、「@」の前に現れないこと。
    このデータのドメインは架空の共通のもの（example.jp など）で、個人を明かさないので漏れに
    数えない。1文字の英字（「P」）は、ドメインの文字と同じでも区切りではないので外さない。"""
    raw = str(seg.get("value") or seg["text"]).upper()
    local, _, domain = raw.partition("@")
    labels = [x for x in domain.split(".") if x]
    runs = {"".join(labels[i:j]) for i in range(len(labels)) for j in range(i + 1, len(labels) + 1)}
    w = w.replace(".", "")
    return bool(w) and w in runs and w not in _norm(local)


def is_informative(t: Token, seg: dict, use_spoken: bool = True) -> bool:
    """このトークンをマスクせずに残すと、個人情報の一部が明かされるか。

    - 数字・英字・「@」・漢数字を書いた語は、いつも数える。ただしメールのドメインの区切りを
      そのまま書いた語（「example」「JP」「CO.JP」で、「@」の前に現れないもの）は数えない
      （_domain_only）。メールの値の文字列も「@」の前だけを使う（英字の読みの「ジェーピー」は、
      「@」の前に J・P の並びがなければ数えない）。
    - 読みが数字の読みだけでできている語（「区/く」「死/し」「さん」「至急/しきゅう」、
      カタカナの「レイ」「マル」、「く の」）は、その数字の並びが値に含まれれば数える：
      3で終わる電話番号の「781さん」は数え、2を含まない番号の中の助詞「に」は数えない。
    - 読みが英字の読みだけでできている語（「慶野/けいの」＝K、「エイピー」＝AP）は、
      その英字の並びが値に含まれれば数える。
    - E2E のカタカナの語の一部が2桁以上の数字に読め、それが値に含まれれば数える
      （「サンシニオン」＝3 4 2 ＋「オン」）。
    - 語が値の一部であるか（「東京」）、値の一部（2文字以上）を含めば数える
      （「前田大」は名字の「前田」を、「マイダメグミ」は「メグミ」を含む）。
      読みも同じように照らす（佐藤に対する「砂糖/さとう」）。

    読みはマスクのルールより広くとる（JUDGE_DIGIT_SPOKEN、LETTER_SPOKEN）：マスクのルールが読めないものを
    判定でも見落とすと、マスクのルールの見落としが漏れに数えられないため。
    ただし、`written` に読みのない E2E の漢字の同音語（「例」＝0、「級」＝9）や、別の字で
    書いた名前（「華子」＝花子）は、これでは見えない。scripts/review.py で人が確かめる。
    use_spoken=False は `written` だけで判定する（E2E の結果にはそれしかない）：
    エンジンを同じ条件で比べるときに使う。"""
    w = _norm(t.written)
    if seg.get("type") == "email" and _domain_only(w, seg):
        return False
    if re.search(r"[0-9A-Z@]", w) or re.fullmatch(r"[〇一二三四五六七八九]+", w):
        return True
    golds = _pieces(seg)
    digit_golds = [g.translate(KANJI_DIGIT) for g in golds]
    readings = _readings(t, use_spoken)
    for r in readings:
        if any(ds in g for ds in _parse(r, JUDGE_DIGIT_SPOKEN) for g in digit_golds):
            return True
        if any(ls in g for ls in _parse(r, LETTER_SPOKEN) for g in golds):
            return True
    # E2E は聞き違えた数字の読みをカタカナで書き、ほかのかなとつなげる
    # （「サンシニオン」＝3 4 2 ＋「オン」）：2桁以上と読めて値に含まれる部分があれば数える
    if KATAKANA_RE.fullmatch(t.written):
        parts = digit_substrings(katakana_to_hiragana(t.written))
        if any(len(ds) >= 2 and any(ds in g for g in digit_golds) for ds in parts):
            return True
    if t.written in UNINFORMATIVE:
        return False
    kata = [_katakana(r) for r in readings if len(r) >= 2]
    # 語（または読み）が値の一部
    if any(k in g for k in kata for g in golds) or (w and any(w in g for g in golds)):
        return True
    # 語（または読み）が値の一部を含む
    return any(len(g) >= 2 and (g in w or any(g in k for k in kata)) for g in golds)


def estimate_offset(tokens: list[Token], segments: list[dict], lo=-800, hi=800, step=10) -> int:
    """トークンの文字列が区間に最もよく合う「音声認識の時刻 − 正解の時刻」（ミリ秒）。"""
    segs = [(s["start_ms"], s["end_ms"], _norm(s["text"])) for s in segments]
    toks = [((t.start + t.end) / 2, _norm(t.written)) for t in tokens if is_content(t)]
    toks = [(m, w) for m, w in toks if w]
    best, best_score = 0, -1
    for d in range(lo, hi + 1, step):
        score = 0
        for mid, w in toks:
            g = mid - d
            for a, b, txt in segs:
                if a <= g < b:
                    score += w in txt
                    break
        if score > best_score:
            best, best_score = d, score
    return best


def assign(tokens: list[Token], segments: list[dict], offset: int, slack: int = 200) -> list[int | None]:
    """トークンごとの区間の番号（どの区間からも遠ければ None）。"""
    out = []
    for t in tokens:
        g = (t.start + t.end) / 2 - offset
        hit, dist = None, None
        for si, s in enumerate(segments):
            if s["start_ms"] <= g < s["end_ms"]:
                hit, dist = si, 0
                break
            d = min(abs(g - s["start_ms"]), abs(g - s["end_ms"]))
            if dist is None or d < dist:
                hit, dist = si, d
        out.append(hit if dist is not None and dist <= slack else None)
    return out


def _by_segment(tokens, seg_of) -> dict:
    by_seg = defaultdict(list)
    for t, si in zip(tokens, seg_of):
        if is_content(t):
            by_seg[si].append(t)
    return by_seg


def leaked_spans(tokens, segments, seg_of, masked: set[int], use_spoken: bool = True) -> set[int]:
    """漏れた、認識された個人情報の区間の番号（score_call と同じ判定）。
    対応のある比較に使う：2つの手法を同じ区間で採点する。"""
    by_seg = _by_segment(tokens, seg_of)
    return {si for si, s in enumerate(segments)
            if s["kind"] == "pii" and by_seg.get(si)
            and any(t.i not in masked and is_informative(t, s, use_spoken) for t in by_seg[si])}


def mcnemar_exact(b: int, c: int) -> float:
    """不一致の数から求める、両側の正確な McNemar 検定の p 値：b は1つ目の手法だけが
    漏らした区間の数、c は2つ目の手法だけが漏らした区間の数。"""
    n = b + c
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def score_call(tokens, segments, seg_of, masked: set[int]) -> dict:
    """1通話・1手法の件数（後で合計する）。"""
    c = defaultdict(int)
    by_seg = _by_segment(tokens, seg_of)
    for si, s in enumerate(segments):
        toks = by_seg.get(si, [])
        if s["kind"] == "pii":
            typ = s["type"]
            if not toks:
                c[f"pii_unrecognized:{typ}"] += 1
                continue
            c[f"pii_total:{typ}"] += 1
            c["pii_tok_total"] += len(toks)
            c["pii_tok_masked"] += sum(t.i in masked for t in toks)
            if not any(t.i not in masked and is_informative(t, s) for t in toks):
                c[f"pii_protected:{typ}"] += 1
            # 同じことを `written` だけで判定したもの（E2E の結果でできるのはこれ）
            if not any(t.i not in masked and is_informative(t, s, use_spoken=False) for t in toks):
                c[f"pii_protected_written:{typ}"] += 1
        else:
            c["other_tok_total"] += len(toks)
            c["other_tok_masked"] += sum(t.i in masked for t in toks)
            if s["kind"] == "nonpii" and toks:
                c[f"nonpii_total:{s['type']}"] += 1
                if any(t.i in masked for t in toks):
                    c[f"nonpii_masked:{s['type']}"] += 1
    unassigned = by_seg.get(None, [])
    c["other_tok_total"] += len(unassigned)
    c["other_tok_masked"] += sum(t.i in masked for t in unassigned)
    return c


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """割合 k/n の95%信頼区間（Wilson のスコア区間）。"""
    if not n:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(c: dict) -> dict:
    types = sorted({k.split(":")[1] for k in c if k.startswith("pii_total:")})
    nptypes = sorted({k.split(":")[1] for k in c if k.startswith("nonpii_total:")})
    tot = sum(c[f"pii_total:{t}"] for t in types)
    prot = sum(c[f"pii_protected:{t}"] for t in types)
    prot_w = sum(c[f"pii_protected_written:{t}"] for t in types)
    nptot = sum(c[f"nonpii_total:{t}"] for t in nptypes)
    npm = sum(c[f"nonpii_masked:{t}"] for t in nptypes)
    n_unrec = sum(c[k] for k in c if k.startswith("pii_unrecognized:"))

    def div(a, b):
        return a / b if b else float("nan")

    return {
        "pii_recall": div(prot, tot),
        "pii_leak": 1 - div(prot, tot),
        "n_leaked": tot - prot,
        "pii_leak_ci95": wilson(tot - prot, tot),
        # `written` だけで判定：Hybrid と E2E で比べられる（E2E には `spoken` がない）
        "pii_leak_written": 1 - div(prot_w, tot),
        "n_leaked_written": tot - prot_w,
        # 音声から見た値：認識されなかった区間は音声でもマスクされない
        "pii_leak_with_unrecognized": div(tot - prot + n_unrec, tot + n_unrec),
        "pii_token_recall": div(c["pii_tok_masked"], c["pii_tok_total"]),
        "overmask_token": div(c["other_tok_masked"], c["other_tok_total"]),
        "overmask_nonpii_numbers": div(npm, nptot),
        "by_type": {t: {"recall": div(c[f"pii_protected:{t}"], c[f"pii_total:{t}"]),
                        "n": c[f"pii_total:{t}"],
                        "unrecognized": c[f"pii_unrecognized:{t}"]} for t in types},
        "nonpii_by_type": {t: {"masked": div(c[f"nonpii_masked:{t}"], c[f"nonpii_total:{t}"]),
                               "n": c[f"nonpii_total:{t}"]} for t in nptypes},
        "n_pii": tot,  # 認識された個人情報の区間の数（pii_leak の分母）
        "n_unrecognized": n_unrec,  # 上の pii_recall・pii_leak からは除いている
    }
