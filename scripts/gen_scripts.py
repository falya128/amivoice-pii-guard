"""個人情報の区間にラベルを付けた、架空のコールセンターの通話の原稿を作る。

1通話は発話のリスト、1発話は区間のリスト。区間は、ただのテキスト、個人情報の区間、
個人情報ではない数字の区間（過剰マスクの指標のため）のどれか。
`text` は人が書くとおりの表記、`tts` は TTS に渡すもの（意図した発音になるよう
読みを書き下したもの）。

値はすべて架空。メールのドメインは例示用に予約されたドメインを使う。

使い方：python scripts/gen_scripts.py [--n 48] [--seed 20261107]
出力：data/calls/calls.jsonl
"""
import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- 語彙
SURNAMES = [  # （漢字, かな, ローマ字）
    ("山田", "ヤマダ", "yamada"), ("佐藤", "サトウ", "sato"), ("鈴木", "スズキ", "suzuki"),
    ("高橋", "タカハシ", "takahashi"), ("田中", "タナカ", "tanaka"), ("伊藤", "イトウ", "ito"),
    ("渡辺", "ワタナベ", "watanabe"), ("中村", "ナカムラ", "nakamura"), ("小林", "コバヤシ", "kobayashi"),
    ("加藤", "カトウ", "kato"), ("吉田", "ヨシダ", "yoshida"), ("松本", "マツモト", "matsumoto"),
    ("井上", "イノウエ", "inoue"), ("木村", "キムラ", "kimura"), ("清水", "シミズ", "shimizu"),
    ("森", "モリ", "mori"), ("池田", "イケダ", "ikeda"), ("橋本", "ハシモト", "hashimoto"),
    ("石川", "イシカワ", "ishikawa"), ("前田", "マエダ", "maeda"),
]
GIVEN = [
    ("太郎", "タロウ", "taro"), ("花子", "ハナコ", "hanako"), ("健一", "ケンイチ", "kenichi"),
    ("美咲", "ミサキ", "misaki"), ("翔太", "ショウタ", "shota"), ("陽子", "ヨウコ", "yoko"),
    ("大輔", "ダイスケ", "daisuke"), ("真由美", "マユミ", "mayumi"), ("直樹", "ナオキ", "naoki"),
    ("さくら", "サクラ", "sakura"), ("誠", "マコト", "makoto"), ("恵", "メグミ", "megumi"),
    ("拓也", "タクヤ", "takuya"), ("由紀", "ユキ", "yuki"), ("浩二", "コウジ", "koji"),
    ("愛", "アイ", "ai"),
]
ADDRESSES = [  # （表記, TTS に渡すもの）
    ("東京都世田谷区桜丘", "とうきょうと、せたがやく、さくらがおか"),
    ("神奈川県横浜市港北区日吉", "かながわけん、よこはましこうほくく、ひよし"),
    ("大阪府大阪市北区天満", "おおさかふ、おおさかし、きたく、てんま"),
    ("埼玉県さいたま市浦和区岸町", "さいたまけん、さいたまし、うらわく、きしちょう"),
    ("愛知県名古屋市千種区今池", "あいちけん、なごやし、ちくさく、いまいけ"),
    ("福岡県福岡市中央区大名", "ふくおかけん、ふくおかし、ちゅうおうく、だいみょう"),
    ("千葉県船橋市本町", "ちばけん、ふなばしし、ほんちょう"),
    ("兵庫県神戸市灘区岩屋", "ひょうごけん、こうべし、なだく、いわや"),
]
BUILDINGS = [("コーポ若葉", "コーポわかば"), ("グリーンハイツ", "グリーンハイツ"),
             ("メゾン桜", "メゾンさくら"), ("サンライズ中央", "サンライズちゅうおう")]
LETTERS = {"A": "エー", "B": "ビー", "C": "シー", "D": "ディー", "E": "イー", "F": "エフ",
           "G": "ジー", "H": "エイチ", "K": "ケー", "M": "エム", "N": "エヌ", "P": "ピー",
           "R": "アール", "S": "エス", "T": "ティー", "Y": "ワイ"}
ALPHA_KANA = {**LETTERS, "I": "アイ", "J": "ジェー", "L": "エル", "O": "オー", "U": "ユー",
              "W": "ダブリュー", "Z": "ゼット", "V": "ブイ", "X": "エックス", "Q": "キュー"}
DOMAINS = [  # （値, 単語としての読み）
    ("example.com", "イグザンプル、ドット、コム"),
    ("example.jp", "イグザンプル、ドット、ジェーピー"),
    ("example.co.jp", "イグザンプル、ドット、シーオー、ドット、ジェーピー"),
]
# 数字の読みと重み：くだけた読み方もときどき出る
DIGIT_READ = {
    "0": [("ぜろ", 6), ("れい", 1), ("まる", 1)], "1": [("いち", 1)],
    "2": [("に", 3), ("にい", 2)], "3": [("さん", 1)], "4": [("よん", 6), ("し", 1)],
    "5": [("ご", 3), ("ごー", 2)], "6": [("ろく", 1)], "7": [("なな", 5), ("しち", 2)],
    "8": [("はち", 1)], "9": [("きゅう", 5), ("く", 1)],
}
ROMAJI_DIGIT = {"0": "ゼロ", "1": "イチ", "2": "ニ", "3": "サン", "4": "ヨン", "5": "ゴ",
                "6": "ロク", "7": "ナナ", "8": "ハチ", "9": "キュウ"}


# ---------------------------------------------------------------- 補助
def T(text, tts=None):
    return {"kind": "text", "text": text, "tts": tts if tts is not None else text}


def P(ptype, text, tts, value, style, alts=()):
    return {"kind": "pii", "type": ptype, "text": text, "tts": tts, "value": value,
            "style": style, "alts": list(alts)}


def NP(ntype, text, tts=None):
    """個人情報では *ない* 数字（マスクすると過剰マスクに数える）。"""
    return {"kind": "nonpii", "type": ntype, "text": text, "tts": tts if tts is not None else text}


def wpick(rng, choices):
    return rng.choices([c for c, _ in choices], weights=[w for _, w in choices])[0]


def kana_digits(rng, s):
    return "".join(wpick(rng, DIGIT_READ[d]) for d in s)


def read_groups(rng, groups, style):
    """区切りに分けた数字の文字列の（tts, alts）を返す。

    styles：digits（TTS が数字を読む）、number（区切りごとに数として読む）、
    kana（1桁ずつ）、filler（kana ＋ えーと）、correction（言い間違えてから直す）
    """
    if style == "digits":
        return "-".join(groups), []
    if style == "number":
        return "、".join(groups), []
    sep = lambda: rng.choice(["の、", "、", "の"])
    parts = [kana_digits(rng, g) for g in groups]
    alts = []
    if style == "filler":
        i = rng.randrange(1, len(parts))
        parts[i] = "えーと、" + parts[i]
    if style == "correction":
        i = rng.randrange(len(groups))
        g = groups[i]
        j = rng.randrange(len(g) - 1)
        wrong = g[:j] + g[j + 1] + g[j] + g[j + 2:]
        if wrong == g:
            wrong = g[:-1] + str((int(g[-1]) + 1) % 10)
        alts.append("".join(groups[:i] + [wrong] + groups[i + 1:]))
        fix = rng.choice(["あ、すみません、", "あ、ちがいます、", "いや、"])
        parts[i] = kana_digits(rng, wrong) + "、" + fix + kana_digits(rng, g)
    out = parts[0]
    for p in parts[1:]:
        out += sep() + p
    return out, alts


def num_style(rng):
    return rng.choices(["digits", "number", "kana", "filler", "correction"],
                       weights=[2, 1, 4, 2, 2])[0]


def rdigits(rng, n):
    return "".join(rng.choice("0123456789") for _ in range(n))


def luhn_complete(prefix15):
    total = 0
    for i, d in enumerate(reversed(prefix15)):
        x = int(d)
        if i % 2 == 0:
            x *= 2
            x -= 9 if x > 9 else 0
        total += x
    return prefix15 + str((10 - total % 10) % 10)


# ---------------------------------------------------------------- 個人情報を作る関数
def make_person(rng):
    return rng.choice(SURNAMES), rng.choice(GIVEN)


def pii_name(person, full=True):
    (sk, skana, sr), (gk, gkana, gr) = person
    if full:
        return P("name", sk + gk, f"{skana} {gkana}", sk + gk, "full",
                 alts=[sk, skana, gkana, skana + gkana])
    return P("name", sk, skana, sk, "surname", alts=[skana])


def pii_phone(rng, style=None):
    if rng.random() < 0.7:
        groups = [rng.choice(["090", "080", "070"]), rdigits(rng, 4), rdigits(rng, 4)]
    else:
        groups = [rng.choice(["03", "06"]), rdigits(rng, 4), rdigits(rng, 4)]
    style = style or num_style(rng)
    tts, alts = read_groups(rng, groups, style)
    return P("phone", "-".join(groups), tts, "".join(groups), style, alts)


def pii_card(rng):
    num = luhn_complete(rng.choice("45") + rdigits(rng, 14))
    groups = [num[i:i + 4] for i in range(0, 16, 4)]
    style = num_style(rng)
    tts, alts = read_groups(rng, groups, style)
    return P("card", " ".join(groups), tts, num, style, alts)


def pii_card_exp(rng):
    mm, yy = rng.randint(1, 12), rng.randint(27, 31)
    return P("card_exp", f"{mm:02d}/{yy}", f"{mm}月の、{yy}年", f"{mm:02d}/{yy}", "text")


def pii_member(rng):
    letter = rng.choice(list(LETTERS))
    digits = rdigits(rng, 7)
    groups = [digits[:3], digits[3:]]
    style = rng.choice(["kana", "kana", "filler", "number", "correction"])
    dtts, alts = read_groups(rng, groups, style)
    lead = LETTERS[letter] + rng.choice(["、", "の、"])
    return P("member_id", letter + digits, lead + dtts, letter + digits, style,
             alts=[letter + a for a in alts] + [digits])


def pii_birth(rng):
    y, m, d = rng.randint(1950, 2004), rng.randint(1, 12), rng.randint(1, 28)
    style = rng.choice(["seireki", "seireki", "wareki", "short"])
    if style == "wareki":
        era, ey = ("昭和", y - 1925) if y < 1989 else ("平成", y - 1988)
        text = f"{era}{ey}年{m}月{d}日"
    elif style == "short":
        text = f"{y}年の{m}月{d}日"
    else:
        text = f"{y}年{m}月{d}日"
    return P("birth", text, text, f"{y:04d}-{m:02d}-{d:02d}", style, alts=[f"{m}月{d}日"])


def pii_address(rng):
    base, base_tts = rng.choice(ADDRESSES)
    c, b, g = rng.randint(1, 5), rng.randint(1, 30), rng.randint(1, 20)
    style = rng.choice(["banchi", "no", "no_kana"])
    if style == "banchi":
        num_text = num_tts = f"{c}丁目{b}番{g}号"
    elif style == "no":
        num_text = num_tts = f"{c}の{b}の{g}"
    else:
        num_text = f"{c}の{b}の{g}"
        num_tts = "の".join(kana_digits(rng, str(x)) if x < 10 else str(x) for x in (c, b, g))
    text, tts = base + num_text, base_tts + "、" + num_tts
    value = f"{base}{c}-{b}-{g}"
    if rng.random() < 0.6:
        bk, btts = rng.choice(BUILDINGS)
        room = f"{rng.randint(1, 5)}0{rng.randint(1, 9)}"
        text += f" {bk}{room}号室"
        tts += f"、{btts}、{room}ごうしつ"
        value += f" {bk}{room}"
    return P("address", text, tts, value, style, alts=[f"{c}-{b}-{g}"])


def pii_email(rng, person):
    (sk, skana, sr), (gk, gkana, gr) = person
    dom, dom_tts = rng.choice(DOMAINS)
    sep, sep_tts = rng.choice([(".", "ドット"), ("_", "アンダーバー"), ("", "")])
    num = rdigits(rng, 2) if rng.random() < 0.5 else ""
    local = sr + sep + gr + num
    style = rng.choice(["word", "word", "spell"])
    if style == "word":
        parts = [skana] + ([sep_tts] if sep_tts else []) + [gkana]
        if num:
            parts.append("".join(ROMAJI_DIGIT[d] for d in num))
        tts = "、".join(parts) + "、アットマーク、" + dom_tts
    else:
        spelled = []
        for ch in local:
            spelled.append(ALPHA_KANA.get(ch.upper()) or ROMAJI_DIGIT.get(ch) or
                           {".": "ドット", "_": "アンダーバー"}[ch])
        tts = "、".join(spelled) + "、アットマーク、" + dom_tts
    # 音声認識は名前の部分を漢字やカタカナで書くことがある（「山田@example.co.jp」）ので、
    # 漏れを採点するときはそれらの表記も個人情報の一部に数える
    alts = [sk, gk, skana, gkana, sk + gk, skana + gkana]
    return P("email", f"{local}@{dom}", tts, f"{local}@{dom}", style, alts=alts)


# ---------------------------------------------------------------- 個人情報ではないもの
def np_price(rng):
    v = rng.choice([980, 1480, 1980, 2750, 3300, 5500, 12800])
    return NP("price", f"{v:,}円", f"{v}円")


def np_date(rng):
    m, d = rng.randint(1, 12), rng.randint(1, 28)
    return NP("date", f"{m}月{d}日")


def np_order(rng):
    v = rdigits(rng, 8)
    style = rng.choice(["digits", "kana"])
    tts, _ = read_groups(rng, [v[:4], v[4:]], style)
    return NP("order_no", f"{v[:4]}-{v[4:]}", tts)


# ---------------------------------------------------------------- 対話
def make_call(rng, idx):
    person = make_person(rng)
    scenario = ["address_change", "card_change", "delivery", "plan"][idx % 4]
    purpose = {"address_change": "住所の変更", "card_change": "お支払いのカードの変更",
               "delivery": "注文した商品のお届け", "plan": "料金プラン"}[scenario]
    op = lambda *s: {"spk": "op", "segs": list(s)}
    cu = lambda *s: {"spk": "cust", "segs": list(s)}
    filler = lambda: rng.choice(["", "えーと、", "あの、"])

    turns = [
        op(T("お電話ありがとうございます。サンプル通販カスタマーセンターでございます。")),
        cu(T(f"{filler()}{purpose}のことでお電話したんですけど。")),
        op(T("かしこまりました。ご本人様確認のため、会員番号をお願いいたします。")),
        cu(T(f"{filler()}会員番号は、"), pii_member(rng), T("です。")),
        op(T("ありがとうございます。続いて、お名前と生年月日をお願いいたします。")),
        cu(pii_name(person), T("です。生年月日は、"), pii_birth(rng), T("です。")),
        # TTS には「様」を書き下して渡す：「様」で始まる区間を VOICEVOX は「よう」と
        # 読む（前の名前は別の区間になっている）
        op(pii_name(person, full=False), T("様、ご本人様の確認がとれました。", "さま、ご本人様の確認がとれました。")),
    ]
    if scenario == "address_change":
        phone = pii_phone(rng)
        turns += [
            cu(T(f"{filler()}引っ越したので、住所を変えたいんです。新しい住所は、"),
               pii_address(rng), T("です。")),
            op(T("かしこまりました。お電話番号にお変わりはございませんか。")),
            cu(T("電話番号も変わりまして、"), phone, T("です。")),
            op(T("復唱いたします。"), pii_phone_repeat(rng, phone), T("でよろしいでしょうか。")),
            cu(T("はい、大丈夫です。")),
            op(T("変更は"), NP("count", "3営業日", "3えいぎょうび"), T("ほどで反映されます。")),
        ]
    elif scenario == "card_change":
        turns += [
            op(T("新しいカード番号をお願いいたします。")),
            cu(T(f"{filler()}カード番号は、"), pii_card(rng), T("です。")),
            op(T("ありがとうございます。有効期限をお願いいたします。")),
            cu(pii_card_exp(rng), T("です。")),
            op(T("ありがとうございます。手数料はかかりません。"), np_date(rng),
               T("のご請求分から切り替わります。")),
        ]
    elif scenario == "delivery":
        turns += [
            op(T("ご注文番号はお分かりになりますか。")),
            cu(T("はい、"), np_order(rng), T("です。")),
            op(T("確認いたします。商品は"), NP("count", "2点", "2てん"), T("で、"), np_date(rng),
               T("にお届けの予定です。発送のご連絡はメールでよろしいでしょうか。")),
            cu(T("はい。メールアドレスは、"), pii_email(rng, person), T("です。")),
        ]
    else:
        turns += [
            op(T("現在のプランは、月額"), np_price(rng), T("でございます。プランビーですと、月額"),
               np_price(rng), T("になります。")),
            cu(T(f"{filler()}じゃあ、ちょっと考えます。あとで折り返してもらえますか。")),
            op(T("かしこまりました。折り返し先のお電話番号をお願いいたします。")),
            cu(pii_phone(rng), T("です。")),
            op(T("では、"), NP("count", "30分", "さんじゅっぷん"), T("以内にお電話いたします。")),
        ]
    turns += [
        op(T("ほかにご不明な点はございますか。")),
        cu(T("いえ、大丈夫です。")),
        op(T("お電話ありがとうございました。")),
    ]
    return {"id": f"call_{idx + 1:03d}", "scenario": scenario, "turns": turns}


def pii_phone_repeat(rng, last):
    """顧客が言ったばかりの電話番号をオペレーターが復唱する。"""
    groups = last["text"].split("-")
    style = rng.choice(["digits", "kana"])
    tts, _ = read_groups(rng, groups, style)
    return P("phone", last["text"], tts, last["value"], style)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--seed", type=int, default=20261107)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    out = ROOT / "data" / "calls"
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    with (out / "calls.jsonl").open("w", encoding="utf-8") as f:
        for i in range(args.n):
            call = make_call(rng, i)
            for t in call["turns"]:
                for s in t["segs"]:
                    if s["kind"] != "text":
                        key = f'{s["kind"]}:{s["type"]}'
                        counts[key] = counts.get(key, 0) + 1
            f.write(json.dumps(call, ensure_ascii=False) + "\n")
    print(f"{args.n} calls -> {out / 'calls.jsonl'}")
    for k in sorted(counts):
        print(f"  {k:<18}{counts[k]}")


if __name__ == "__main__":
    main()
