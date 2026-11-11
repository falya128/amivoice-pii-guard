"""言い回しを変えたテスト用データの通話の原稿（ルールを固定した後に、ほかの言い回しにも効くかを確かめる）。

開発用データ（gen_scripts.py）はいつも同じ型で個人情報を予告し（「会員番号は、」
「生年月日は、」「お名前と…」の後の文）、M2・M3 の文脈のルールはそれに合わせて
書いた。このセットは個人情報の作り方は同じままで、対話を変える。piiguard/detect.py の
文脈のキーワードを含まない言い回し（例：「ご連絡先」「お届け先」「お生まれの年月日」）、
開発用データにない予告（「お問い合わせ番号」）、通話の最初の名乗り、「はい、」で始まる
答え、復唱なしも含む。

出力は data/calls/calls.jsonl と同じ形式なので、--data heldout で同じ
合成・劣化・認識・評価の流れが使える。

使い方：python scripts/gen_heldout.py [--n 24] [--seed 20261108]
出力：data/heldout/calls.jsonl（id は ho_001 …）
"""
import argparse
import json
import random
from pathlib import Path

import gen_scripts as G

ROOT = Path(__file__).resolve().parent.parent
T, NP = G.T, G.NP


def pick(rng, xs):
    return rng.choice(xs)


def np_time(rng):
    h = rng.randint(1, 6)
    return NP("time", f"{h}時ごろ", f"{h}じごろ")


def np_inquiry(rng):
    v = G.rdigits(rng, 8)
    style = rng.choice(["digits", "kana"])
    tts, _ = G.read_groups(rng, [v[:4], v[4:]], style)
    return NP("order_no", f"{v[:4]}-{v[4:]}", tts)


def suffix(rng):
    return T(pick(rng, ["です。", "になります。", "なんですけど。", "です、はい。"]))


def make_call(rng, idx):
    person = G.make_person(rng)
    scenario = ["address_change", "card_change", "delivery", "plan"][idx % 4]
    purpose = {"address_change": pick(rng, ["住所の変更", "引っ越しの手続き"]),
               "card_change": pick(rng, ["支払いのカードの変更", "クレジットカードの切り替え"]),
               "delivery": pick(rng, ["頼んだ荷物", "注文した品物の配達"]),
               "plan": pick(rng, ["今のプラン", "月々の料金"])}[scenario]
    # 空のテキストの区間（任意のフィラーから生じる）は捨てる：TTS で合成できない
    keep = lambda segs: [s for s in segs if s["kind"] != "text" or s["text"]]
    op = lambda *s: {"spk": "op", "segs": keep(s)}
    cu = lambda *s: {"spk": "cust", "segs": keep(s)}
    filler = lambda: pick(rng, ["", "えーと、", "あの、", "えっと、"])

    turns = [op(T(pick(rng, ["お電話ありがとうございます。サンプル通販でございます。",
                             "はい、サンプル通販サポート窓口です。",
                             "お待たせいたしました。サンプル通販、担当の者です。"])))]
    self_intro = rng.random() < 0.5
    if self_intro:
        # 最初に名乗る名字。前に「名前」のキーワードはない
        turns.append(cu(T("もしもし、"), G.pii_name(person, full=False),
                        T(f"と申しますが、{purpose}のことでちょっと。")))
    else:
        turns.append(cu(T(f"{filler()}{purpose}のことで電話したんですが。")))

    # 本人確認：会員番号
    turns.append(op(T(pick(rng, ["ご本人確認のため、会員番号をお願いできますか。",
                                 "お客様番号を頂戴してもよろしいでしょうか。",
                                 "ご登録のIDを、お手元にございましたらお願いします。"]))))
    turns.append(cu(T(pick(rng, ["はい、", filler() or "えっと、", "ちょっと待ってください。えーと、"])),
                    G.pii_member(rng), suffix(rng)))

    # 名前（まだ言っていなければ）と生年月日
    if not self_intro:
        turns.append(op(T(pick(rng, ["お名前をフルネームでお願いします。",
                                     "ご契約者様のお名前を伺えますか。"]))))
        turns.append(cu(T(pick(rng, ["はい、", ""])), G.pii_name(person), T(pick(rng, ["です。", "といいます。"]))))
    turns.append(op(T(pick(rng, ["生年月日もお願いいたします。",
                                 "お誕生日を教えていただけますか。",
                                 "念のため、お生まれの年月日をお願いします。"]))))
    turns.append(cu(T(pick(rng, ["はい、", "えーと、", ""])), G.pii_birth(rng),
                    T(pick(rng, ["です。", "生まれです。"]))))
    confirm = rng.choice(["full", "surname", "none"])
    # TTS には「様」を「さま」と書いて渡す：「様」で始まる区間を VOICEVOX は「よう」と
    # 読む（前の名前は別の区間になっている）
    if confirm == "full":
        turns.append(op(G.pii_name(person), T("様でいらっしゃいますね。確認がとれました。",
                                              "さまでいらっしゃいますね。確認がとれました。")))
    elif confirm == "surname":
        turns.append(op(T("ありがとうございます、"), G.pii_name(person, full=False), T("様。", "さま。")))
    else:
        turns.append(op(T("ありがとうございます。確認できました。")))

    if scenario == "address_change":
        phone = G.pii_phone(rng)
        turns += [
            cu(T(pick(rng, ["引っ越しまして、今度のところは、", "お届け先を、", "新しいのは、"])),
               G.pii_address(rng), T(pick(rng, ["です。", "に変えてください。", "でお願いします。"]))),
            op(T(pick(rng, ["ご連絡先にお変わりはございませんか。", "携帯のほうも変わられましたか。"]))),
            cu(T(pick(rng, ["それも変わって、", "はい、こっちに、"])), phone, suffix(rng)),
        ]
        if rng.random() < 0.5:
            turns.append(op(G.pii_phone_repeat(rng, phone), T("で間違いございませんか。")))
            turns.append(cu(T("はい。")))
        turns.append(op(T("手続きは"), NP("count", "5営業日", "5えいぎょうび"), T("ほどかかります。")))
    elif scenario == "card_change":
        turns += [
            op(T(pick(rng, ["新しいカードの番号をお願いします。", "お手元のカードの、表の数字を読み上げていただけますか。"]))),
            cu(T(filler()), G.pii_card(rng), suffix(rng)),
            op(T(pick(rng, ["期限もお願いします。", "月と年が書いてあるところもお願いします。"]))),
            cu(G.pii_card_exp(rng), suffix(rng)),
            op(T("ありがとうございます。"), G.np_date(rng), T("ご請求分からの切り替えです。")),
        ]
    elif scenario == "delivery":
        label = pick(rng, ["ご注文番号", "お問い合わせ番号", "伝票の番号"])
        turns += [
            op(T(f"{label}はお分かりになりますか。")),
            cu(T("はい、"), np_inquiry(rng), suffix(rng)),
            op(T("お調べします。"), NP("count", "3点", "3てん"), T("のうち、残りは"), G.np_date(rng),
               T("のお届けです。")),
            op(T(pick(rng, ["発送のお知らせはどちらにお送りしましょうか。",
                            "ご連絡用のアドレスをお願いできますか。"]))),
            cu(T(pick(rng, ["じゃあ、", "えーと、"])), G.pii_email(rng, person), T(pick(rng, ["で。", "にお願いします。"]))),
        ]
    else:
        turns += [
            op(T("今のプランは月額"), G.np_price(rng), T("で、上のプランだと"), G.np_price(rng), T("です。")),
            cu(T(f"{filler()}ちょっと考えたいので、あとで電話もらえますか。")),
            op(T(pick(rng, ["折り返し先をお願いします。", "ご連絡のつく番号をお願いします。"]))),
            cu(T(pick(rng, ["携帯で、", "えっと、", ""])), G.pii_phone(rng), suffix(rng)),
            op(T("では、"), np_time(rng), T("にお掛けします。")),
        ]
    turns += [
        op(T(pick(rng, ["ほかにございますか。", "ほかにご不明な点はございますか。"]))),
        cu(T(pick(rng, ["いえ、以上です。", "大丈夫です。"]))),
        op(T("お電話ありがとうございました。")),
    ]
    return {"id": f"ho_{idx + 1:03d}", "scenario": scenario, "turns": turns}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261108)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    out = ROOT / "data" / "heldout"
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
