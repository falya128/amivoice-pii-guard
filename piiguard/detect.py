"""個人情報を見つけるルール。どの手法も、マスクするトークンの番号の集合を返す。

M0  文字起こしの文字列に素朴な正規表現
M1  正規化した文字列（数字の区切り、全角、漢数字）＋ゆるめた正規表現
    ＋単純な「<名前>様」のルール
M2ns  `spoken` を使わない M2：数字は `written` だけから取る。連なりを作るときも、
      その桁数を数えるときも（アブレーション）
M2  トークン単位のルール
      R1  数字・英字の連なり。数字は `written` と `spoken` から組み立てる（Hybrid）。
          1つの読みが複数の数字を持つこともある（「至急/しきゅう」＝4 9）
      R2  キーワードの後の住所・メールの範囲と、「@」の前後のメール
      R3  「様」「さん」の前の名前と、名前を尋ねる質問への答え
M3  M2 ＋信頼度による安全側の処理（個人情報の文脈の近くの信頼度の低いトークン）

文字列の手法は、文字→トークンの対応表で正規表現の一致をトークンに戻す。
そのため、どの手法でも同じ音声マスクを動かせる。
"""
import re

from .tokens import Token, is_punct

# ---------------------------------------------------------------- 共通の語彙
DIGIT_SPOKEN = {
    "ぜろ": "0", "れい": "0", "まる": "0", "いち": "1", "に": "2", "にい": "2", "さん": "3",
    "よん": "4", "し": "4", "ご": "5", "ごー": "5", "ろく": "6", "なな": "7", "しち": "7",
    "はち": "8", "きゅう": "9", "く": "9",
}
KANJI_DIGIT = str.maketrans("〇一二三四五六七八九", "0123456789")
ZEN2HAN = str.maketrans("０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"
                        "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ＠．－",
                        "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                        "abcdefghijklmnopqrstuvwxyz@.-")
# 文脈のキーワード → それが予告する個人情報の種類
KEYWORDS = {
    "電話番号": "phone", "番号": "number", "カード": "card", "会員": "member_id",
    "生年月日": "birth", "誕生日": "birth", "住所": "address", "郵便": "address",
    "メール": "email", "アドレス": "email", "有効期限": "card_exp", "期限": "card_exp",
    "名前": "name",
}
FILLERS = {"えー", "えーと", "えっと", "あの", "あ"}
RUN_SEP = {"の", "、", "-", "ー", "−", "丁目", "番", "番地", "号", "年",
           "すみません", "ちがいます", "違います", "いや"} | FILLERS
RUN_TAIL = {"丁目", "番", "番地", "号", "号室", "年"}  # 最後の数字の後に取り込む単位
ERAS = {"昭和", "平成", "令和"}  # 連なりの前に取り込む（生年月日）
UNITS = ("円", "個", "点", "分", "件", "営業日", "時", "時間", "秒", "回", "ヶ月", "か月",
         "%", "パーセント", "割", "人前")
SPAN_END = {"です", "。", "でございます", "になります", "？"}
# 読みだけが「数字」で、たいていは接頭辞か助詞のもの（「ご本人様」「…日になります」）：
# 連なりの途中には入れてよいが、連なりの終わりにはしない
EDGE_FUNC = {"ご", "に"}
EMAIL_TAIL = 5  # 「@」の後にマスクする句読点以外のトークン数（開発用データのドメインは最大5）
TLD = {"JP", "COM", "NET", "ORG", "ジェーピー", "コム", "ネット"}  # アドレスはここで終わる
NAME_STOP = {"本人", "客", "皆", "奥", "お客", "ご本人", "神", "王", "同", "様", "さん"}
NAME_Q_WINDOW = 12  # 「名前」から、それを尋ねる質問の終わりまでのトークン数
NAME_END = {"です", "と", "申します", "。", "でございます"}  # 名前そのものの直後に来てよいもの
NAME_RE = re.compile(r"[一-龥々ァ-ヶー]+")
HIRA_NAME_RE = re.compile(r"[ぁ-ゖ]{2,4}")  # ひらがなで書かれた下の名前（さくら）
WINDOW = 20  # 文脈のキーワードを探してさかのぼるトークン数
SOFT_PERIOD_CONF = 0.8  # 音声認識が入れた「。」でこれより自信がないものは、住所・メールの範囲を閉じない
NOT_PII_ID = ("注文",)  # 注文番号として予告された数字は個人情報ではない
# 「<キーワード>の<これら>」は通話の用件を言っているだけで（「住所の変更」）、この後に値は来ない
TOPIC_ONLY = {"変更"}
DATE_MAX_DIGITS = 4  # ただの「<月>月<日>日」の数字は最大4桁
EXPIRY_WINDOW = 8  # 日付から「有効期限」の質問までさかのぼるトークン数


# ---------------------------------------------------------------- 文字列の手法
M0_PATTERNS = {
    "phone": r"0\d{1,4}-\d{1,4}-\d{4}|0\d{9,10}",
    "card": r"\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}",
    "email": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "birth": r"(?:19|20)\d{2}年\d{1,2}月\d{1,2}日",
    "member_id": r"[A-Z]\d{7}",
    "address": r"\d+丁目\d+番\d+号",
    "card_exp": r"\d{2}/\d{2}",
}
M1_PATTERNS = {
    "phone": r"0\d{1,4}-?\d{1,4}-?\d{3,4}",
    "card": r"\d{4}-?\d{4}-?\d{4}-?\d{4}|\d{13,16}",
    "email": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "birth": r"(?:19|20)\d{2}年の?\d{1,2}月\d{1,2}日|(?:昭和|平成|令和)\d{1,2}年の?\d{1,2}月\d{1,2}日",
    "member_id": r"[A-Z]-?\d{6,8}",
    "address": r"\d+丁目\d+番地?\d*号?|\d+-\d+-\d+",
    "card_exp": r"\d{1,2}/\d{2}|\d{1,2}月の?\d{2}年",
    "name": r"(?<![一-龥々ァ-ヶー])(?!本人|客|皆)[一-龥々ァ-ヶー]{1,6}(?=様)",
}


def _text_map(tokens: list[Token]) -> tuple[list[str], list[int]]:
    chars, idx = [], []
    for t in tokens:
        for c in t.written:
            chars.append(c)
            idx.append(t.i)
    return chars, idx


def _normalize(tokens: list[Token]) -> tuple[str, list[int]]:
    chars, idx = [], []
    for t in tokens:
        w = t.written.translate(ZEN2HAN)
        if re.fullmatch(r"[〇一二三四五六七八九]+", w):
            w = w.translate(KANJI_DIGIT)
        for c in w:
            chars.append(c.upper() if c.isascii() and c.isalpha() else c)
            idx.append(t.i)
    # 数字・英字の間の区切りを1つの「-」にまとめる
    out_c, out_i = [], []
    seps = set("、, 　-ー−・") | {"の"}
    k = 0
    while k < len(chars):
        c = chars[k]
        if c in seps and out_c and re.match(r"[0-9A-Z]", out_c[-1]):
            j = k
            while j < len(chars) and chars[j] in seps:
                j += 1
            if j < len(chars) and chars[j].isdigit():
                out_c.append("-")
                out_i.append(idx[k])
                k = j
                continue
        out_c.append(c)
        out_i.append(idx[k])
        k += 1
    return "".join(out_c), out_i


def _regex_mask(text: str, idx: list[int], patterns: dict) -> set[int]:
    masked = set()
    for pat in patterns.values():
        for m in re.finditer(pat, text):
            masked.update(idx[m.start():m.end()])
    return masked


def detect_m0(tokens):
    chars, idx = _text_map(tokens)
    return _regex_mask("".join(chars), idx, M0_PATTERNS)


def detect_m1(tokens):
    text, idx = _normalize(tokens)
    return _regex_mask(text, idx, M1_PATTERNS)


# ---------------------------------------------------------------- トークンの手法
def written_digits(t: Token) -> int:
    w = t.written.translate(ZEN2HAN)
    n = sum(c.isdigit() for c in w)
    if not n and re.fullmatch(r"[〇一二三四五六七八九]+", w):
        n = len(w)
    return n


def reading_digits(reading: str | None) -> set[str]:
    """かなの読みを、残らず数字の読みに分ける分け方のすべてを、数字の文字列で返す：
    「しきゅう」（至急、「4 9」の誤認識）→ {"49"}、「ごさん」（誤算）→ {"53"}。
    読みが数字の読みだけでできていなければ空。"""
    if not reading or reading == "_":
        return set()
    out: set[str] = set()

    def rec(i: int, acc: str) -> None:
        if i == len(reading):
            out.add(acc)
            return
        for k, v in DIGIT_SPOKEN.items():
            if reading.startswith(k, i):
                rec(i + len(k), acc + v)

    rec(0, "")
    return out


KATAKANA_RE = re.compile(r"[ァ-ヶー]+")
KATAKANA_MIN_DIGITS = 3  # 「サンプル」（3）「マルチ」（0）にも1つある：カタカナの語は3つ続いて初めて数える


def katakana_to_hiragana(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def digit_substrings(reading: str) -> dict[str, int]:
    """かなの読みのうち、残らず数字の読みに分けられる部分が表す数字の文字列と、
    その部分を読める最も少ない桁数：
    「さんしにおん」→ {"342": 3, "34": 2, ...}。"""
    out: dict[str, int] = {}
    for i in range(len(reading)):
        for j in range(i + 1, len(reading) + 1):
            ds = reading_digits(reading[i:j])
            if ds:
                shortest = min(map(len, ds))
                for d in ds:
                    out[d] = min(out.get(d, shortest), shortest)
    return out


def katakana_digits(written: str) -> int:
    """E2E のカタカナの語が持つ数字の桁数：E2E は聞き違えた数字の読みをカタカナで書き、
    ほかのかなとつなげてしまう（「サンシニオン」＝3 4 2 ＋「オン」、
    「ナサンゴク」＝「ナ」＋3 5 9）。数字の読みでできた最も長い部分を、控えめに
    （最も少ない桁数で）数え、3桁以上のときだけ返す。"""
    if not KATAKANA_RE.fullmatch(written):
        return 0
    n = max(digit_substrings(katakana_to_hiragana(written)).values(), default=0)
    return n if n >= KATAKANA_MIN_DIGITS else 0


def _katakana_lead(tokens, i: int) -> bool:
    """数字の読みを2つだけ持つカタカナの語で、書かれた数字の前に来るもの
    （「マルクレ の 6 0 8 2…」＝0 9 0-6082…）：単独で数えるには短すぎるが
    （「マルチ」、サンプルの「サンクル」）、後に書かれた数字が続くなら別
    （「の」「-」をはさんでもよい）。"""
    t = tokens[i]
    if not KATAKANA_RE.fullmatch(t.written) or katakana_digits(t.written):
        return False
    if max(digit_substrings(katakana_to_hiragana(t.written)).values(), default=0) < 2:
        return False
    for u in tokens[i + 1:i + 3]:
        if written_digits(u):
            return True
        if u.written not in {"の", "-", "ー", "−"}:
            return False
    return False


def digits_of(t: Token, use_spoken: bool = True) -> int:
    """トークンが持つ数字の桁数。読み（spoken）が誤認識を救う：1桁（「区/く」）、
    または読み全体が数字の読みなら複数桁（「至急/しきゅう」）。
    数字の読みが3つ続くカタカナの語は `written` から数える。"""
    w = t.written.translate(ZEN2HAN)
    n = sum(c.isdigit() for c in w)
    if n:
        return n
    if re.fullmatch(r"[〇一二三四五六七八九]+", w):
        return len(w)
    if n := katakana_digits(t.written):
        return n
    if use_spoken and t.spoken in DIGIT_SPOKEN:
        return 1
    if use_spoken:
        # 最も短い分け方：「4桁以上」のルールには、桁数が少ないほうが控えめな数え方
        return min(map(len, reading_digits(t.spoken)), default=0)
    return 0


def is_letter(t: Token) -> bool:
    return bool(re.fullmatch(r"[A-Za-z]", t.written.translate(ZEN2HAN)))


def keyword_of(t: Token) -> str | None:
    """トークンが予告する個人情報の種類。1つのトークンに複数のキーワードが入ることがある
    （「会員番号」「郵便番号」で1トークン）：一般的な「番号」より具体的な種類を優先する。"""
    found = [typ for kw, typ in KEYWORDS.items() if kw in t.written]
    specific = [typ for typ in found if typ != "number"]
    return (specific or found or [None])[0]


def _context(tokens, i, types=None, window: int = WINDOW) -> bool:
    for j in range(max(0, i - window), i):
        k = keyword_of(tokens[j])
        if k and (types is None or k in types):
            return True
    return False


def _announced_as_not_pii(tokens, i) -> bool:
    """トークン i から始まる連なりが、いちばん近いキーワードが予告する数字で、
    そのキーワードが注文番号であること。マスクせずに残すのは「注文番号」の後の最初の
    書かれた数字だけ（次の発話に来ることもある：「ご注文番号はおわかりになりますか。はい。0 9 6…」）。
    その後に言われた数字（「…12345です。あと連絡先は 090…」）は残さない。"""
    for j in range(i - 1, max(-1, i - WINDOW - 1), -1):
        if keyword_of(tokens[j]):
            around = (tokens[j - 1].written if j > 0 else "") + tokens[j].written
            if not any(w in around for w in NOT_PII_ID):
                return False
            # 書かれた数字・英字だけを見る：「おわかりになりますか」には読みの「に」がある
            return not any(written_digits(t) or is_letter(t) for t in tokens[j + 1:i])
    return False


def pii_keywords(tokens) -> list[int]:
    """個人情報の値を予告する文脈のキーワードの番号。注文番号は除き、
    用件を言っているだけのキーワード（「住所の変更」「カードの変更」）も除く。
    ほかの「<キーワード>の…」は数える：「番号の方をお願いします」「郵便番号の 0…」。
    聞き取れなかった区間をマスクする保険と CLI の警告で使い、マスクのルールでは使わない。"""
    out = []
    for j, t in enumerate(tokens):
        if not keyword_of(t):
            continue
        around = (tokens[j - 1].written if j > 0 else "") + t.written
        nxt = [tokens[k].written for k in range(j + 1, min(j + 3, len(tokens)))]
        topic_only = len(nxt) == 2 and nxt[0] == "の" and nxt[1] in TOPIC_ONLY
        if not any(w in around for w in NOT_PII_ID) and not topic_only:
            out.append(j)
    return out


def unmasked_contexts(tokens, masked: set[int], window: int = WINDOW) -> list[int]:
    """後の `window` トークンにマスクしたものが1つもない個人情報のキーワード：値はおそらく
    認識されなかった（または検出されなかった）ので、その音声は残っている。"""
    return [j for j in pii_keywords(tokens)
            if not any(k in masked for k in range(j + 1, min(len(tokens), j + window + 1)))]


def _ends_span(t: Token) -> bool:
    """住所・メールの範囲の終わり。信頼度の低い「。」はたいてい音声認識が長い読み上げの
    途中に入れたものなので、範囲を閉じない。"""
    if t.written == "。" and t.conf < SOFT_PERIOD_CONF:
        return False
    return t.written in SPAN_END


PLACE_CHARS = set("都道府県市区町村郡")
EMAIL_PART_RE = re.compile(r"[A-Za-z0-9@.\-_]+")


def _continues(tokens, k: int, typ: str) -> bool:
    """k の「。」が値の後ではなく値の途中にあること：E2E は読み上げた住所
    （「大阪 府 。 大阪 市」）や1文字ずつ言ったメール（「i 。 S H i OK 。 AWA」）の
    途中に、自信のある「。」を入れる。後に続くものがまだ値らしければ途中とみなす：
    住所なら、次の2語以内に地名か数字。メールなら、英数字、短いかな
    （「いい」「ええ」は英字の E、A の読み「イー」「エー」）、またはカタカナの「…ドット」。"""
    nxt = [t for t in tokens[k + 1:k + 6] if not is_punct(t)][:2]
    if not nxt:
        return False
    if typ == "address":
        def place(t):
            w = t.written.translate(ZEN2HAN)
            return bool(PLACE_CHARS & set(w)) or any(c.isdigit() for c in w)
        first = nxt[0].written
        return place(nxt[0]) or (len(nxt) > 1 and re.fullmatch(r"[一-龥々]{1,3}", first) is not None
                                 and place(nxt[1]))
    w = nxt[0].written.translate(ZEN2HAN)
    return bool(EMAIL_PART_RE.fullmatch(w) or re.fullmatch(r"[ぁ-ゖ]{1,2}", w)
                or (KATAKANA_RE.fullmatch(w) and "ドット" in w))


def _is_tld(t: Token) -> bool:
    w = t.written.translate(ZEN2HAN).upper()
    return w in TLD or any(w.endswith("." + d) for d in TLD if d.isascii())


def _runs(tokens, use_spoken: bool = True):
    """数字・英字の最長の連なり。途中に区切りやフィラーをはさんでよい。
    use_spoken=False のときは、読みだけが数字のトークン（「区/く」「死/し」）で
    連なりを始めることも延ばすこともしない（M2ns のアブレーション）。"""
    n = len(tokens)
    lead = {i for i in range(n) if _katakana_lead(tokens, i)}

    def unit(k):
        t = tokens[k]
        return digits_of(t, use_spoken) or is_letter(t) or k in lead

    runs, i = [], 0
    while i < n:
        if unit(i):
            j, last = i, i
            while j + 1 < n and (unit(j + 1) or tokens[j + 1].written in RUN_SEP):
                j += 1
                if unit(j):
                    last = j
            # 末尾の、数字のように読める接頭辞・助詞（「…25日 ご本人様」）は連なりに含めない
            while last > i and tokens[last].written in EDGE_FUNC:
                last -= 1
                while last > i and not unit(last):
                    last -= 1
            # 後ろの単位（例：「5」「号」、「1970」「年」）と前の元号を取り込む
            while last + 1 < n and tokens[last + 1].written in RUN_TAIL:
                last += 1
            start = i - 1 if i > 0 and tokens[i - 1].written in ERAS else i
            runs.append((start, last))
            i = last + 1
        else:
            i += 1
    return runs


def _plausible_date(words: str) -> bool:
    """どの「<n>月」も月として、どの「<n>日」も日としてありうること。日付に聞き違えた
    数字（会員番号の「83日 18月」）は、マスクせずに残す日付ではない。"""
    return (all(1 <= int(m) <= 12 for m in re.findall(r"(\d+)月", words))
            and all(1 <= int(d) <= 31 for d in re.findall(r"(\d+)日", words)))


def _is_excluded(tokens, a, b) -> bool:
    """連なりが識別子ではなく、金額・個数・ただの日付に見えること。"""
    nxt = tokens[b + 1].written if b + 1 < len(tokens) else ""
    tail = tokens[b].written
    # 単位は次の語そのもの（「円」）か、最後のトークンに書き込まれたもの（「100円」）。
    # 単位と同じ字で始まるだけの語（「分かりました」「回答」「件名」）は単位ではない
    if nxt in UNITS or any(tail.endswith(u) for u in UNITS):
        return True
    words = "".join(t.written for t in tokens[a:b + 1]) + nxt
    # ただの日付（「4月12日」）。ただし長いもの（「5月」で始まる誤認識のカード番号）や、
    # 生年月日・カードの有効期限として予告されたものは除く。有効期限は尋ねられた直後に
    # 答えるので、短い範囲だけを見る（数文後に言われた請求日はマスクせずに残す）。
    if (re.search(r"\d+月", words) and "年" not in words and _plausible_date(words)
            and sum(written_digits(t) for t in tokens[a:b + 1]) <= DATE_MAX_DIGITS
            and not _context(tokens, a, {"birth"})
            and not _context(tokens, a, {"card_exp"}, window=EXPIRY_WINDOW)):
        return True
    return False


TOPIC = {"は", "が"}  # "住所は…", "メールアドレスが…"
SPAN_MAX = 40  # 住所・メールの範囲がキーワードの後に続いてよいトークン数
AT_BACK = 8  # メールのローカル部として取る「@」の前のトークン数


def _rule_digit_runs(tokens, use_spoken: bool) -> set[int]:
    """R1：識別子らしい数字・英字の連なり。"""
    masked = set()
    for a, b in _runs(tokens, use_spoken):
        nd = sum(digits_of(t, use_spoken) for t in tokens[a:b + 1])
        nw = sum(written_digits(t) for t in tokens[a:b + 1])
        nl = sum(is_letter(t) for t in tokens[a:b + 1])
        if nd == 0:
            # 英字だけ：1文字ずつ言ったメールか、ID の英字の部分
            if nl >= 3 and _context(tokens, a, {"email", "member_id"}):
                masked.update(range(a, b + 1))
            continue
        # 読みだけの数字（「ご」「に」「し」…）はよくある語：書かれた数字の連なりを
        # 延ばすのはよいが、それだけなら3つ以上続く必要がある
        if nw == 0 and nd < 3:
            continue
        if _is_excluded(tokens, a, b) or _announced_as_not_pii(tokens, a):
            continue
        if nd >= 4 or _context(tokens, a):
            masked.update(range(a, b + 1))
    return masked


def _rule_keyword_spans(tokens) -> set[int]:
    """R2：「<住所|メールアドレス>は … です」。キーワードとその助詞の後から、
    文の終わりまでのすべて。メールの範囲は、トップレベルドメインか、
    「@」の EMAIL_TAIL トークン後でも終わる。"""
    masked, n = set(), len(tokens)
    for i, t in enumerate(tokens):
        typ = keyword_of(t)
        if typ not in {"address", "email"}:
            continue
        particle = next((j for j in range(i + 1, min(i + 3, n)) if tokens[j].written in TOPIC), None)
        if particle is None:
            continue
        after_at = None  # 「@」以降にマスクした句読点以外のトークン数
        for k in range(particle + 1, min(n, particle + SPAN_MAX + 1)):
            if _ends_span(tokens[k]) and not (tokens[k].written == "。" and _continues(tokens, k, typ)):
                break
            if is_punct(tokens[k]):
                continue
            masked.add(k)
            if typ == "email" and _is_tld(tokens[k]):
                break
            if after_at is not None:
                after_at += 1
                if after_at >= EMAIL_TAIL:
                    break
            if "@" in tokens[k].written.translate(ZEN2HAN):
                after_at = 0
    return masked


def _rule_at_sign(tokens) -> set[int]:
    """R2'：「@」で見つけたメール。前にキーワードがあってもなくてもよい。
    ドメインの部分には上限がある（トップレベルドメインか EMAIL_TAIL トークン）：
    音声認識がアドレスの後の「です」を落とすと、上限がなければ範囲がオペレーターの
    次の文まで続いてしまう。"""
    masked = set()
    for i, t in enumerate(tokens):
        if "@" not in t.written.translate(ZEN2HAN):
            continue
        masked.add(i)
        k = i - 1
        while k >= 0 and i - k <= AT_BACK and not is_punct(tokens[k]) and tokens[k].written not in TOPIC:
            masked.add(k)
            k -= 1
        k, taken = i + 1, 0
        while k < len(tokens) and taken < EMAIL_TAIL and not _ends_span(tokens[k]):
            if not is_punct(tokens[k]):
                masked.add(k)
                taken += 1
                if _is_tld(tokens[k]):
                    break
            k += 1
    return masked


def _rule_honorific(tokens) -> set[int]:
    """R3：「様」「さん」の直前の、名前らしいトークン2つまで（「木村 様」）。"""
    masked = set()
    for i, t in enumerate(tokens):
        if t.written not in {"様", "さん"}:
            continue
        for k in (i - 1, i - 2):
            if k < 0 or not NAME_RE.fullmatch(tokens[k].written) or tokens[k].written in NAME_STOP:
                break
            masked.add(k)
    return masked


def _rule_name_answer(tokens) -> set[int]:
    """R3'：名前を尋ねる質問への答え（「お名前を…？ 石川拓也です」）。"""
    masked, n = set(), len(tokens)
    for i, t in enumerate(tokens):
        if keyword_of(t) != "name":
            continue
        # 質問の終わり。NAME_Q_WINDOW トークン以内
        end = next((k for k in range(i + 1, min(n, i + NAME_Q_WINDOW + 1))
                    if tokens[k].written in {"。", "？", "?"}), None)
        if end is None:
            continue
        cand, k = [], end + 1
        while k < n and len(cand) < 4:
            w = tokens[k].written
            if w in NAME_END or w == "は" or keyword_of(tokens[k]):
                break
            if w in FILLERS and not cand:  # "えーと、石川…"
                k += 1
                continue
            if NAME_RE.fullmatch(w) or (cand and HIRA_NAME_RE.fullmatch(w)):
                cand.append(k)
            elif not is_punct(tokens[k]):
                break
            k += 1
        # 名前は答えの終わりに来る（「石川拓也です」「…と申します」）。ほかのものが
        # 続く語（「確認が取れました」）は次の文で、名前ではない
        nxt = tokens[k] if k < n else None
        if cand and (nxt is None or len(cand) == 4 or nxt.written in NAME_END or keyword_of(nxt)):
            masked.update(cand)
    return masked


def detect_m2(tokens, use_spoken: bool = True):
    return (_rule_digit_runs(tokens, use_spoken) | _rule_keyword_spans(tokens) | _rule_at_sign(tokens)
            | _rule_honorific(tokens) | _rule_name_answer(tokens))


DEFAULT_THETA = 0.7  # 開発中に決めた値。テスト用データの評価のために変えていない


def detect_m3(tokens, theta: float = DEFAULT_THETA, use_spoken: bool = True):
    """M2 の後、マスクしたトークンの隣か文脈のキーワードの後にある信頼度の低いトークンを
    マスクする（マスクした集合から2回まで広げる）。"""
    masked = detect_m2(tokens, use_spoken)
    for _ in range(2):
        add = set()
        for t in tokens:
            if t.i in masked or is_punct(t) or t.conf >= theta:
                continue
            near_mask = (t.i - 1 in masked) or (t.i + 1 in masked)
            if near_mask or _context(tokens, t.i):
                add.add(t.i)
        if not add:
            break
        masked |= add
    return masked


# 手法の名前 → ルールの関数
METHODS = {
    "M0": lambda toks, **kw: detect_m0(toks),
    "M1": lambda toks, **kw: detect_m1(toks),
    "M2ns": lambda toks, **kw: detect_m2(toks, use_spoken=False),
    "M2": lambda toks, **kw: detect_m2(toks),
    "M3": lambda toks, theta=DEFAULT_THETA, **kw: detect_m3(toks, theta),
}
