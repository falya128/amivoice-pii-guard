"""検出のルール、音声マスク、採点の回帰テスト。

実行：python -m unittest discover -s tests   （pip install -e . の後で）

トークンは「written/spoken@conf」と書く。spoken を省くと written と同じ、
conf を省くと1.0。音声の区間を予想できるよう、各トークンに100ミリ秒の枠を割り当てる。
"""
import sys
import tempfile
import unittest
from pathlib import Path

from piiguard.amivoice import SYNC_MAX_BYTES, check_size
from piiguard.detect import (METHODS, detect_m0, detect_m1, detect_m2, detect_m3, pii_keywords,
                             unmasked_contexts)
from piiguard.evaluate import assign, is_informative, leaked_spans, mcnemar_exact, wilson
from piiguard.mask_audio import coverage, intervals, merge, unheard
from piiguard.tokens import Token, render

DIGIT_KANA = {"0": "ぜろ", "1": "いち", "2": "に", "3": "さん", "4": "よん", "5": "ご",
              "6": "ろく", "7": "なな", "8": "はち", "9": "きゅう", "-": "_"}


def toks(spec: str) -> list[Token]:
    out = []
    for k, item in enumerate(spec.split()):
        conf = 1.0
        if "@" in item and not item.startswith("@"):
            item, c = item.rsplit("@", 1)
            conf = float(c)
        w, _, s = item.partition("/")
        s = s or DIGIT_KANA.get(w, w)
        out.append(Token(k, w, s, conf, k * 100, k * 100 + 90))
    return out


def masked_words(tokens, masked):
    return [t.written for t in tokens if t.i in masked]


PHONE = "電話番号 は 0 9 0 - 1 2 3 4 - 5 6 7 8 です 。"


class TextMethods(unittest.TestCase):
    def test_m0_joined_phone(self):
        t = toks(PHONE)
        self.assertEqual("".join(masked_words(t, detect_m0(t))), "090-1234-5678")

    def test_m0_misses_comma_split_digits(self):
        t = toks("電話番号 は 0 9 0 、 1 2 3 4 、 5 6 7 8 です 。")
        self.assertEqual(detect_m0(t), set())

    def test_m1_normalizes_comma_split_digits(self):
        t = toks("電話番号 は 0 9 0 、 1 2 3 4 、 5 6 7 8 です 。")
        self.assertEqual("".join(masked_words(t, detect_m1(t))), "090、1234、5678")

    def test_m1_name_before_sama_but_not_honninsama(self):
        t = toks("石川 様 、 ご 本人 様 の 確認")
        self.assertEqual(masked_words(t, detect_m1(t)), ["石川"])


class TokenMethod(unittest.TestCase):
    def test_phone_run(self):
        t = toks(PHONE)
        self.assertEqual("".join(masked_words(t, detect_m2(t))), "090-1234-5678")

    def test_spoken_digits_with_filler_inside(self):
        # 読みが数字の誤認識の語（書かれた数字は1つもない）。
        # 連なりの途中にフィラーがある
        t = toks("会員番号 は 区/く 市/し えーと 午/ご 荷/に です")
        self.assertEqual(masked_words(t, detect_m2(t)), ["区", "市", "えーと", "午", "荷"])

    def test_spoken_only_two_is_not_enough(self):
        t = toks("会員番号 は 区/く 市/し です")
        self.assertEqual(detect_m2(t), set())

    def test_spoken_only_needs_three(self):
        t = toks("ご 本人 様 に お 送り")
        self.assertEqual(detect_m2(t), set())

    def test_price_and_count_excluded(self):
        t = toks("月額 1980 円 で 、 3 営業日 ほど です")
        self.assertEqual(detect_m2(t), set())

    def test_plain_date_excluded_without_birth_context(self):
        t = toks("商品 は 4月 12日 に お届け")
        self.assertEqual(detect_m2(t), set())

    def test_birth_date_in_context(self):
        t = toks("生年月日 は 1985 年 3月 14日 です")
        self.assertEqual(masked_words(t, detect_m2(t)), ["1985", "年", "3月", "14日"])

    def test_birth_date_era_absorbed(self):
        t = toks("生年月日 は 昭和 41年 10月 9日 です")
        self.assertEqual(masked_words(t, detect_m2(t)), ["昭和", "41年", "10月", "9日"])

    def test_long_run_starting_with_month_is_not_a_date(self):
        # 最初の区切りを「5月」と誤認識したカード番号
        t = toks("カード 番号 は 5月 8 3 4 5 9 4 1 9 0 です")
        self.assertIn("5月", masked_words(t, detect_m2(t)))
        self.assertEqual(len(masked_words(t, detect_m2(t))), 10)

    def test_card_expiry_recognized_as_date(self):
        t = toks("有効期限 を お願い いたします 。 6月 30日 です")
        self.assertEqual(masked_words(t, detect_m2(t)), ["6月", "30日"])

    def test_billing_date_after_expiry_not_masked(self):
        t = toks("有効期限 を お願い いたします 。 5月 の 29年 です 。 ありがとう ございます 。 "
                 "手数料 は かかり ません 。 6月 12日 の ご請求分 から")
        self.assertNotIn("6月", masked_words(t, detect_m2(t)))

    def test_order_number_not_masked(self):
        t = toks("ご注文番号 は お分かり です か 。 はい 、 1234 - 5678 です")
        self.assertEqual(detect_m2(t), set())

    def test_number_after_other_keyword_still_masked(self):
        t = toks("お電話番号 を お願い します 。 090 - 1234 - 5678 です")
        self.assertEqual("".join(masked_words(t, detect_m2(t))), "090-1234-5678")

    def test_spelled_letters_in_email_context(self):
        t = toks("メール アドレス を お願い します 。 H A S H I です")
        self.assertEqual(masked_words(t, detect_m2(t)), ["H", "A", "S", "H", "I"])

    def test_letters_without_context_not_masked(self):
        t = toks("プラン は A B C の 三つ です")
        self.assertEqual(detect_m2(t), set())

    def test_address_span(self):
        t = toks("新しい 住所 は 、 大阪府 大阪市 北区 天満 5 丁目 24 番 5 号 です 。")
        self.assertEqual(masked_words(t, detect_m2(t)),
                         ["大阪府", "大阪市", "北区", "天満", "5", "丁目", "24", "番", "5", "号"])

    def test_email_around_at(self):
        t = toks("アドレス は 、 山田 @ example . co . jp です")
        # 句読点のトークン（「.」）は意図してマスクせずに残す
        self.assertEqual(masked_words(t, detect_m2(t)), ["山田", "@", "example", "co", "jp"])

    def test_address_span_survives_unsure_period(self):
        t = toks("住所 は 、 大阪府 大阪市 。@0.65 グリーン ハイツ 203 号室 です 。")
        self.assertEqual(masked_words(t, detect_m2(t)),
                         ["大阪府", "大阪市", "グリーン", "ハイツ", "203", "号室"])

    def test_address_span_ends_at_sure_period(self):
        t = toks("住所 は 、 大阪府 大阪市 。 かしこまりました")
        self.assertEqual(masked_words(t, detect_m2(t)), ["大阪府", "大阪市"])

    def test_name_after_question(self):
        t = toks("お 名前 を お願い いたします 。 石川 拓也 です 。")
        self.assertEqual(masked_words(t, detect_m2(t)), ["石川", "拓也"])

    def test_hiragana_given_name(self):
        t = toks("お 名前 を お願い いたします 。 加藤 さくら です 。")
        self.assertEqual(masked_words(t, detect_m2(t)), ["加藤", "さくら"])

    def test_filler_before_name(self):
        t = toks("お 名前 を お願い いたします 。 えーと 石川 拓也 です 。")
        self.assertEqual(masked_words(t, detect_m2(t)), ["石川", "拓也"])

    def test_email_span_stops_at_tld(self):
        # 音声認識が「です」を落とした：オペレーターの次の文はマスクせずに残る
        t = toks("アドレス は 、 山田 @ example . JP 他 に ご 不明 な 点 は")
        self.assertEqual(masked_words(t, detect_m2(t)), ["山田", "@", "example", "JP"])

    def test_email_span_is_bounded_without_tld(self):
        t = toks("アドレス は 、 山田 @ example . 他 に ご 不明 な 点 は ございます か")
        m = masked_words(t, detect_m2(t))
        self.assertEqual(len(m) - m.index("@") - 1, 5)
        self.assertNotIn("ございます", m)

    def test_honorific_go_does_not_end_a_run(self):
        t = toks("生年月日 は 1964年 10月 25日 ご/ご 本人 様 の 確認")
        self.assertEqual(masked_words(t, detect_m2(t)), ["1964年", "10月", "25日"])

    def test_kana_last_digit_kept(self):
        # 「7813」を「781」＋「さん」と認識：末尾のかなの数字も番号の一部
        t = toks("番号 は 0 8 0 2 8 0 0 781/ななひゃくはちじゅういち さん です")
        self.assertIn("さん", masked_words(t, detect_m2(t)))

    def test_name_rule_skips_the_next_sentence(self):
        # 顧客の答えは認識されなかった：「確認」は名前ではない
        t = toks("お 名前 と 生年月日 を お願い いたします 。 確認 が 取れ ました")
        self.assertEqual(detect_m2(t), set())

    def test_name_rule_needs_the_question_nearby(self):
        t = toks("お 名前 と ご 住所 と お 電話 と メール と 年齢 と 職業 を 全部 確認 し ます 。 石川 です")
        self.assertNotIn("石川", masked_words(t, detect_m2(t)))

    def test_double_sama_masks_only_the_name(self):
        t = toks("木村 様 様 の 確認")
        self.assertEqual(masked_words(t, detect_m2(t)), ["木村"])

    def test_one_token_member_keyword_is_member_id(self):
        # 「会員番号」を1トークンで書く音声認識：それでも英字には会員番号の文脈が要る
        t = toks("会員番号 は E F G です")
        self.assertEqual(masked_words(t, detect_m2(t)), ["E", "F", "G"])

    def test_m3_grows_low_confidence_neighbours(self):
        t = toks("会員番号 は 人@0.5 9 4 3 3 1 8 4 です")
        self.assertNotIn(2, detect_m2(t))
        self.assertIn(2, detect_m3(t, theta=0.7))

    def test_m3_ignores_confident_tokens(self):
        t = toks("会員番号 は 人 9 4 3 3 1 8 4 です")
        self.assertEqual(detect_m3(t), detect_m2(t))


class Informative(unittest.TestCase):
    SEG = {"text": "昭和41年10月9日", "value": "1966-10-09", "alts": ["10月9日"]}

    def test_era_or_year_alone_is_not_a_leak(self):
        for w in ("昭和", "年"):
            self.assertFalse(is_informative(toks(w)[0], self.SEG), w)

    def test_digits_are_a_leak(self):
        self.assertTrue(is_informative(toks("41年")[0], self.SEG))

    def test_kana_name_in_email_is_a_leak_with_alts(self):
        seg = {"text": "yamada.taro@example.com", "value": "yamada.taro@example.com",
               "alts": ["山田", "太郎", "ヤマダ", "タロウ"]}
        self.assertTrue(is_informative(toks("ヤマダ")[0], seg))


class AudioMask(unittest.TestCase):
    def test_token_mode_pads_masked_run(self):
        t = toks("a b c d e")
        self.assertEqual(intervals(t, {1, 2}, mode="token", pad=10), [(90, 300)])

    def test_gapfill_reaches_neighbours(self):
        t = toks("a b c d e")
        t[2].start, t[2].end = 600, 690   # 音声認識が空けた400ミリ秒のすき間
        t[3].start, t[3].end = 700, 790
        self.assertEqual(intervals(t, {2}, mode="gapfill", pad=10), [(190, 700)])

    def test_offset_shifts_to_audio_time(self):
        t = toks("a b c")
        self.assertEqual(intervals(t, {1}, mode="token", pad=0, offset=40), [(60, 150)])

    def test_coverage(self):
        self.assertAlmostEqual(coverage([(0, 50), (75, 100)], 0, 100), 0.75)
        self.assertEqual(coverage([], 10, 10), 1.0)

    def test_render(self):
        t = toks("電話 は 0 9 0 です")
        self.assertEqual(render(t, {2, 3, 4}), "電話は＊＊＊です")

    def test_merge_joins_overlaps(self):
        self.assertEqual(merge([(50, 80), (0, 60), (100, 120)]), [(0, 80), (100, 120)])


def with_gap(spec: str, at: int, gap_ms: int) -> list[Token]:
    """`spec` から作ったトークン。トークン `at` の前に gap_ms の無音（何も認識されない）を入れる。"""
    t = toks(spec)
    for x in t[at:]:
        x.start += gap_ms
        x.end += gap_ms
    return t


class Guard(unittest.TestCase):
    """安全側に倒す音声の保険：認識された語がない音声を抑える。"""

    def test_context_suppresses_gap_after_pii_keyword(self):
        t = with_gap("電話番号 を お願い し ます 。 はい ありがとう", 6, 2000)
        self.assertEqual(unheard(t, "context"), [(490, 2600)])  # 「。」からではなく「ます」から

    def test_context_ignores_gap_without_keyword(self):
        t = with_gap("ご用件 を お願い し ます 。 はい ありがとう", 6, 2000)
        self.assertEqual(unheard(t, "context"), [])

    def test_gap_measured_between_words_not_punctuation(self):
        t = with_gap("電話番号 を お願い し ます 。 はい", 6, 2000)
        t[5].end = 2500  # 無音にまたがって伸びた「。」があっても、すき間は隠れない
        self.assertEqual(unheard(t, "context"), [(490, 2600)])

    def test_all_includes_call_edges(self):
        t = with_gap("はい ありがとう", 0, 500)
        self.assertEqual(unheard(t, "all", total_ms=2000), [(0, 500), (690, 2000)])

    def test_off(self):
        t = with_gap("電話番号 を 。 はい", 3, 2000)
        self.assertEqual(unheard(t, "off"), [])

    def test_topic_mention_is_not_a_pii_keyword(self):
        self.assertEqual(pii_keywords(toks("住所 の 変更 です")), [])
        self.assertEqual(pii_keywords(toks("ご 注文番号 は")), [])
        self.assertEqual(pii_keywords(toks("ご 住所 を お願い")), [1])

    def test_unmasked_context_warning(self):
        t = toks("電話番号 を お願い し ます 。 はい 。")
        self.assertEqual(unmasked_contexts(t, set()), [0])
        self.assertEqual(unmasked_contexts(t, {6}), [])


class Scoring(unittest.TestCase):
    def test_wilson_interval(self):
        lo, hi = wilson(11, 253)
        self.assertAlmostEqual(lo, 0.0244, places=3)
        self.assertAlmostEqual(hi, 0.0761, places=3)
        self.assertEqual(wilson(0, 10)[0], 0.0)

    def test_m2ns_ignores_spoken_digits(self):
        t = toks("番号 は ご/ご ろく/ろく なな/なな です")  # 数字は読みにだけある
        self.assertEqual(masked_words(t, METHODS["M2"](t)), ["ご", "ろく", "なな"])
        self.assertEqual(METHODS["M2ns"](t), set())

    def test_m2ns_does_not_extend_runs_with_spoken_digits(self):
        # 書かれた連なりの中で「9」を 区/く と誤認識：数字だとわかるのは `spoken` だけ
        t = toks("番号 は 5 1 1 区/く の 2 5")
        self.assertIn("区", masked_words(t, METHODS["M2"](t)))
        self.assertNotIn("区", masked_words(t, METHODS["M2ns"](t)))
        self.assertEqual(masked_words(t, METHODS["M2ns"](t)), ["5", "1", "1", "2", "5"])

    def test_leaked_spans_and_mcnemar(self):
        t = toks("番号 は 0 9 0 です")
        segs = [{"kind": "text", "text": "番号は", "start_ms": 0, "end_ms": 200},
                {"kind": "pii", "type": "phone", "text": "090", "value": "090", "start_ms": 200, "end_ms": 500},
                {"kind": "text", "text": "です", "start_ms": 500, "end_ms": 600}]
        seg_of = assign(t, segs, 0)
        self.assertEqual(leaked_spans(t, segs, seg_of, set()), {1})
        self.assertEqual(leaked_spans(t, segs, seg_of, {2, 3, 4}), set())
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_exact(11, 0), 2 / 2 ** 11)
        self.assertAlmostEqual(mcnemar_exact(2, 0), 0.5)


class Cli(unittest.TestCase):
    def test_engine_guessed_from_saved_result(self):
        from piiguard.__main__ import guess_engine
        self.assertEqual(guess_engine(toks("番号 は 0")), "a-general")
        e2e = [Token(0, "番号", None, 0.5, 0, 90), Token(1, "0", None, 0.6, 100, 190)]
        self.assertEqual(guess_engine(e2e), "a2-ja-general")


class SyncLimit(unittest.TestCase):
    def test_oversized_file_rejected_before_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            big = Path(tmp) / "big.wav"
            with big.open("wb") as f:
                f.truncate(SYNC_MAX_BYTES + 1)
            with self.assertRaises(ValueError):
                check_size(big)


class Scripts(unittest.TestCase):
    def test_run_asr_meta_path_accepts_relative_wav_dir(self):
        import os
        root = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(root / "scripts"))
        import run_asr
        relative = Path(os.path.relpath(root / "out" / "masked" / "x.wav"))  # CLI で打ち込んだとおり
        self.assertFalse(relative.is_absolute())
        self.assertEqual(run_asr.rel(relative), "out/masked/x.wav")  # どの OS でも「/」


class FailOpen(unittest.TestCase):
    """以前は警告もなく漏れていた例。"""

    def test_order_number_spares_only_its_own_number(self):
        t = toks("注文番号 は 1 2 3 4 5 です 。 あと 連絡 先 は 0 9 0 1 2 3 4 5 6 7 8 です")
        self.assertEqual(masked_words(t, detect_m2(t)), list("09012345678"))

    def test_order_number_answered_in_the_next_turn(self):
        # 「おわかりに」には読みだけの数字（に）があるが、番号に数えてはいけない
        t = toks("ご 注文 番号 は おわかり に/に なり ます か 。 はい 。 0 9 6 - 2 4 3 8 です")
        self.assertEqual(detect_m2(t), set())

    def test_word_starting_like_a_unit_does_not_exclude(self):
        for nxt in ("分かり", "回答", "件名"):
            t = toks(f"電話番号 は 0 9 0 1 2 3 4 5 6 7 8 {nxt} ました")
            self.assertEqual(masked_words(t, detect_m2(t)), list("09012345678"), nxt)

    def test_unit_still_excludes(self):
        t = toks("合計 1 2 3 4 円 です")
        self.assertEqual(detect_m2(t), set())

    def test_keyword_followed_by_no_still_announces(self):
        self.assertEqual(pii_keywords(toks("お 電話番号 の 方 を お願い")), [1])
        self.assertEqual(pii_keywords(toks("郵便番号 の 0 4 1")), [0])
        self.assertEqual(pii_keywords(toks("カード の 変更 です")), [])


class EngineFairScoring(unittest.TestCase):
    """読みだけが数字のトークンが漏らすのはその数字だけで、use_spoken=False のときは
    E2E から見える根拠だけを数える。"""
    PHONE = {"text": "080-2800-7813", "value": "08028007813", "alts": []}
    SPANS = [{"kind": "pii", "type": "phone", "text": "0686990557", "value": "0686990557",
              "start_ms": 0, "end_ms": 900}]

    def test_reading_counts_when_the_digit_is_in_the_value(self):
        self.assertTrue(is_informative(toks("区/く")[0], {"text": "S8994009", "value": "S8994009"}))
        self.assertTrue(is_informative(toks("さん")[0], self.PHONE))

    def test_particle_reading_a_digit_not_in_the_value(self):
        self.assertFalse(is_informative(toks("に")[0], self.SPANS[0]))

    def test_written_only_ignores_spoken(self):
        seg = {"text": "S8994009", "value": "S8994009"}
        self.assertFalse(is_informative(toks("区/く")[0], seg, use_spoken=False))
        self.assertTrue(is_informative(toks("さん")[0], self.PHONE, use_spoken=False))  # かなそのもの


def e2e(w: str) -> Token:
    """E2E のトークン（`spoken` がない）。"""
    return Token(0, w, None, 1.0, 0, 90)


class JudgeReadsMoreThanTheDetector(unittest.TestCase):
    """判定はマスクのルールが読めないものも読む：マスクのルールの見落としが、判定の見落としにならないように
    （開発用データで見つかったもの）。"""
    NAME = {"type": "name", "text": "前田真由美", "value": "前田真由美",
            "alts": ["前田", "マエダ", "マユミ", "マエダマユミ"]}
    PHONE0 = {"text": "090-1470-9713", "value": "09014709713", "alts": []}
    CARD = {"text": "5119 2511 5447 5848", "value": "5119251154475848", "alts": []}
    MEMBER_K = {"text": "K1858552", "value": "K1858552", "alts": ["1858552"]}
    MEMBER_E = {"text": "E6060059", "value": "E6060059", "alts": ["6060059"]}

    def test_word_that_contains_part_of_the_value(self):
        self.assertTrue(is_informative(toks("前田大/まえだひろし")[0], self.NAME))  # 名字の「前田」
        seg = {"type": "name", "text": "前田恵", "value": "前田恵", "alts": ["前田", "マエダ", "メグミ", "マエダメグミ"]}
        self.assertTrue(is_informative(e2e("マイダメグミ"), seg, use_spoken=False))

    def test_given_name_kanji_is_part_of_the_value(self):
        seg = {"type": "name", "text": "清水花子", "value": "清水花子", "alts": ["清水", "シミズ", "ハナコ", "シミズハナコ"]}
        self.assertTrue(is_informative(e2e("花子さん"), seg, use_spoken=False))
        # 別の字で書いた名前は読みがないと見えない：scripts/review.py で人が確かめる
        self.assertFalse(is_informative(e2e("華子"), seg, use_spoken=False))

    def test_single_katakana_digit(self):
        self.assertTrue(is_informative(e2e("レイ"), self.PHONE0, use_spoken=False))
        self.assertTrue(is_informative(e2e("マル"), self.PHONE0, use_spoken=False))
        self.assertFalse(is_informative(e2e("レイ"), self.CARD, use_spoken=False))  # 0 を含まない

    def test_readings_the_detector_does_not_know(self):
        self.assertTrue(is_informative(toks("合志/ごうし")[0], self.CARD))   # 5 4
        self.assertTrue(is_informative(toks("久野/くの")[0], {"text": "5349 0814", "value": "53490814"}))  # 9 の
        self.assertFalse(is_informative(toks("合志/ごうし")[0], self.CARD, use_spoken=False))

    def test_letter_readings(self):
        self.assertTrue(is_informative(toks("慶野/けいの")[0], self.MEMBER_K))
        self.assertFalse(is_informative(toks("慶野/けいの")[0], self.MEMBER_E))
        self.assertTrue(is_informative(toks("いい")[0], self.MEMBER_E, use_spoken=False))
        self.assertFalse(is_informative(toks("いい")[0], self.MEMBER_K, use_spoken=False))
        # 伸ばす音を母音で書いたもの、「ー」の落ちたもの（開発用データ：E2E の「ええ」、Hybrid の「ある」）
        email = {"type": "email", "text": "maeda@example.jp", "value": "maeda@example.jp", "alts": []}
        self.assertTrue(is_informative(e2e("ええ"), email, use_spoken=False))  # maeda の A
        member_r = {"text": "R1814331", "value": "R1814331", "alts": []}
        self.assertTrue(is_informative(toks("ある/ある")[0], member_r))
        self.assertFalse(is_informative(toks("ある/ある")[0], self.MEMBER_K))

    def test_email_domain_is_not_a_leak(self):
        """ドメインは個人を明かさない：「@」の前に現れない英字だけの語は数えない。"""
        seg = {"type": "email", "text": "tanaka.mayumi81@example.jp", "value": "tanaka.mayumi81@example.jp",
               "alts": ["田中", "タナカ"]}
        for w in ("example", "JP", "example.jp"):
            self.assertFalse(is_informative(e2e(w), seg, use_spoken=False), w)
        self.assertFalse(is_informative(e2e("ジェーピー"), seg, use_spoken=False))  # 読みもドメインなら数えない
        for w in ("tanaka", "M", "81", "@", "TANAKA.MAYUMI81@EXAMPLE.JP"):
            self.assertTrue(is_informative(e2e(w), seg, use_spoken=False), w)
        # 「@」の前にも現れる英字は数える（maeda の A・E は example にもある）
        seg2 = {"type": "email", "text": "maeda@example.jp", "value": "maeda@example.jp", "alts": []}
        self.assertTrue(is_informative(e2e("E"), seg2, use_spoken=False))
        # 1文字の英字はドメインの区切りではないので、ドメインの文字と同じでも外さない
        self.assertTrue(is_informative(e2e("P"), seg, use_spoken=False))
        seg3 = {"type": "email", "text": "kimura@example.co.jp", "value": "kimura@example.co.jp", "alts": []}
        for w in ("CO", "co.jp", "EXAMPLE.CO.JP"):
            self.assertFalse(is_informative(e2e(w), seg3, use_spoken=False), w)
        self.assertTrue(is_informative(e2e("EXAMPLEJ"), seg3, use_spoken=False))  # 区切りの途中まで


class Review(unittest.TestCase):
    def test_sheet_round_trip(self):
        """候補を書き出し、書き込んだ判定を残したまま書き出し直せること。"""
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        import review
        rows, n_pii, n_auto, n_unrec, n_calls = review.candidates("a2-ja-general", "calls", "clean16", "M2",
                                                                  0.7)
        self.assertEqual(n_calls, 48)
        self.assertGreater(len(rows), 0)
        self.assertTrue(all(r["漏れ"] == "" for r in rows))
        self.assertLessEqual(n_auto + len(rows), n_pii)

    def test_fillers_are_not_candidates(self):
        """言いよどみ・助詞だけが残った区間は候補にしない。カタカナで書かれたもの（E2E の「ア」）も。"""
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        import review
        for w in ("ア", "あ", "エート", "の", "違い", "すみません"):
            self.assertTrue(review.never_informative(w), w)
        for w in ("例", "桜", "マル", "レイ", "コム"):
            self.assertFalse(review.never_informative(w), w)

    def test_ask_records_answers_and_stops(self):
        """--ask：不正な入力は聞き直し、s は飛ばし、q でやめる。答えるたびに保存する。"""
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        import contextlib
        import io
        import review
        rows = [{c: "" for c in review.COLUMNS} for _ in range(4)]
        rows[0]["漏れ"] = "0"  # 判定済みは聞かない
        answers = iter(["x", "1", "例は0と読める", "s", "q"])
        saved = []
        with contextlib.redirect_stdout(io.StringIO()):
            review.ask(rows, lambda: saved.append([r["漏れ"] for r in rows]), read=lambda _: next(answers))
        self.assertEqual([r["漏れ"] for r in rows], ["0", "1", "", ""])
        self.assertEqual(rows[1]["メモ"], "例は0と読める")
        self.assertEqual(saved, [["0", "1", "", ""]])


class Freeze(unittest.TestCase):
    def test_status_reports_changes(self):
        from piiguard import freeze
        with tempfile.TemporaryDirectory() as tmp:
            orig = freeze.FREEZE_FILE
            try:
                freeze.FREEZE_FILE = Path(tmp) / "rules_freeze.json"
                self.assertEqual(freeze.status()["state"], "not frozen")
                hashes = freeze.rule_hashes()
                freeze.FREEZE_FILE.write_text('{"hashes": %s}' % str(hashes).replace("'", '"'), encoding="utf-8")
                self.assertEqual(freeze.status()["state"], "frozen")
                hashes["piiguard/detect.py"] = "0" * 64
                freeze.FREEZE_FILE.write_text('{"hashes": %s}' % str(hashes).replace("'", '"'), encoding="utf-8")
                self.assertEqual(freeze.status()["changed"], ["piiguard/detect.py"])
            finally:
                freeze.FREEZE_FILE = orig


class CliExitStatus(unittest.TestCase):
    """保存した結果で端から端まで：出力が書き出され、キーワードの後がマスクされていなければ終了コード3。"""

    def run_cli(self, tokens: list[dict]) -> tuple[int, Path]:
        import json
        import subprocess
        import numpy as np
        from piiguard.audio import write_wav
        tmp = Path(tempfile.mkdtemp())
        write_wav(tmp / "c.wav", np.zeros(16000 * 3, dtype=np.float32), 16000)
        (tmp / "c.json").write_text(json.dumps({"results": [{"tokens": tokens}]}), encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "piiguard", str(tmp / "c.wav"), "--from-json",
                            str(tmp / "c.json"), "--out", str(tmp / "out")], capture_output=True)
        return r.returncode, tmp / "out"

    @staticmethod
    def tok(w, s, a):
        return {"written": w, "spoken": s, "confidence": 1.0, "starttime": a, "endtime": a + 90}

    def test_masked_number_exits_0(self):
        words = ["電話番号", "は"] + list("09012345678")
        code, out = self.run_cli([self.tok(w, DIGIT_KANA.get(w, w), k * 100) for k, w in enumerate(words)])
        self.assertEqual(code, 0)
        self.assertEqual((out / "c.masked.txt").read_text(encoding="utf-8").strip(), "電話番号は＊＊＊")
        self.assertTrue((out / "c.masked.wav").exists())

    def test_unmasked_keyword_exits_3_after_writing(self):
        code, out = self.run_cli([self.tok("電話番号", "でんわばんごう", 0), self.tok("を", "を", 100),
                                  self.tok("お願い", "おねがい", 200)])
        self.assertEqual(code, 3)
        self.assertTrue((out / "c.masked.txt").exists())

    def test_nothing_recognized_writes_nothing(self):
        code, out = self.run_cli([])
        self.assertNotIn(code, (0, 3))
        self.assertFalse(out.exists())

    def test_result_of_another_recording_is_refused(self):
        # 3秒の WAV に9秒までの語：その JSON はこの録音の結果ではない
        words = ["電話番号", "は"] + list("09012345678")
        code, out = self.run_cli([self.tok(w, DIGIT_KANA.get(w, w), 1000 + k * 600) for k, w in enumerate(words)])
        self.assertNotIn(code, (0, 3))
        self.assertFalse(out.exists())

    def test_not_a_wav_is_an_error_not_a_traceback(self):
        import subprocess
        tmp = Path(tempfile.mkdtemp())
        (tmp / "c.wav").write_bytes(b"not a wav")
        (tmp / "c.json").write_text("{}", encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "piiguard", str(tmp / "c.wav"), "--from-json",
                            str(tmp / "c.json"), "--out", str(tmp / "out")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)
        self.assertIn("error:", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertFalse((tmp / "out").exists())

    def test_not_an_amivoice_result_is_an_error_not_a_traceback(self):
        import subprocess
        import wave
        tmp = Path(tempfile.mkdtemp())
        with wave.open(str(tmp / "c.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\0\0" * 1600)
        bad = ("[]", '{"results": [{"tokens": [{"written": "a", "starttime": "x"}]}]}', '{"results": "x"}')
        for i, text in enumerate(bad):
            (tmp / f"{i}.json").write_text(text, encoding="utf-8")
            r = subprocess.run([sys.executable, "-m", "piiguard", str(tmp / "c.wav"), "--from-json",
                                str(tmp / f"{i}.json"), "--out", str(tmp / "out")], capture_output=True, text=True)
            self.assertEqual(r.returncode, 1, text)
            self.assertNotIn("Traceback", r.stderr, text)
        self.assertFalse((tmp / "out").exists())

    def test_saved_result_with_bom_is_read(self):
        # Windows で保存した認識結果の JSON は先頭に BOM が付くことがある
        import json
        import subprocess
        import numpy as np
        from piiguard.audio import write_wav
        tmp = Path(tempfile.mkdtemp())
        write_wav(tmp / "c.wav", np.zeros(16000, dtype=np.float32), 16000)
        res = {"results": [{"tokens": [{"written": "はい", "spoken": "はい", "confidence": 1.0,
                                        "starttime": 100, "endtime": 300}]}]}
        (tmp / "c.json").write_bytes(b"\xef\xbb\xbf" + json.dumps(res).encode("utf-8"))
        r = subprocess.run([sys.executable, "-m", "piiguard", str(tmp / "c.wav"), "--from-json",
                            str(tmp / "c.json"), "--out", str(tmp / "out")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((tmp / "out" / "c.masked.txt").exists())


class AppkeyFile(unittest.TestCase):
    def test_env_with_bom_is_read(self):
        # Windows（PowerShell 5.1 の Out-File など）で作った .env は先頭に BOM が付く
        import os
        from unittest import mock
        from piiguard import amivoice
        tmp = Path(tempfile.mkdtemp())
        (tmp / ".env").write_bytes(b"\xef\xbb\xbf" + b"AMIVOICE_APPKEY=from-bom-file\n")
        env = {k: v for k, v in os.environ.items() if k != "AMIVOICE_APPKEY"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(Path, "cwd", return_value=tmp):
            self.assertEqual(amivoice.load_appkey(), "from-bom-file")


class MultiDigitReadings(unittest.TestCase):
    """読みが複数の数字になる誤認識の語（「至急/しきゅう」＝4 9）は、
    マスクされもせず、漏れにも数えられていなかった。"""

    def test_reading_splits_into_digits(self):
        from piiguard.detect import reading_digits
        self.assertEqual(reading_digits("しきゅう"), {"49"})
        self.assertEqual(reading_digits("ごさん"), {"53"})
        self.assertEqual(reading_digits("でんわ"), set())

    def test_detector_masks_it_inside_a_run(self):
        t = toks("電話番号 は 0 3 2 6 4 6 5 至急/しきゅう 1 です 。")
        self.assertIn("至急", masked_words(t, detect_m2(t)))

    def test_ablation_does_not_use_it(self):
        t = toks("電話番号 は 0 3 2 6 4 6 5 至急/しきゅう 1 です 。")
        self.assertNotIn("至急", masked_words(t, detect_m2(t, use_spoken=False)))

    def test_alone_it_is_not_enough(self):
        # 書かれた数字のない、読みだけの数字が2つ：ふつうの語（「至急ご対応」）
        t = toks("至急/しきゅう ご 対応 し ます")
        self.assertEqual(detect_m2(t), set())

    def test_evaluator_counts_it_when_the_digits_are_in_the_value(self):
        seg = {"text": "03-2646-5491", "value": "03-2646-5491", "alts": []}
        self.assertTrue(is_informative(toks("至急/しきゅう")[0], seg))
        self.assertFalse(is_informative(toks("至急/しきゅう")[0], {"text": "090-1111-2222", "value": "", "alts": []}))
        # written だけの判定（E2E と同じ条件）では `spoken` を読まない
        self.assertFalse(is_informative(toks("至急/しきゅう")[0], seg, use_spoken=False))

    def test_evaluator_counts_a_homophone_of_the_name(self):
        seg = {"text": "佐藤", "value": "佐藤", "alts": ["サトウ"]}
        self.assertTrue(is_informative(toks("砂糖/さとう")[0], seg))
        self.assertFalse(is_informative(toks("確認/かくにん")[0], seg))


class FreezeScope(unittest.TestCase):
    def test_scoring_scripts_are_frozen_too(self):
        from piiguard.freeze import RULE_FILES
        for f in ("scripts/evaluate.py", "scripts/mask_audio.py", "scripts/residual.py", "piiguard/paths.py"):
            self.assertIn(f, RULE_FILES)


class DateAndOffset(unittest.TestCase):
    """ありえない日付は日付として残さないこと。--offset dev が、開発用データをそのエンジンで
    認識していない条件でも動くこと。"""

    def test_impossible_date_is_not_a_date(self):
        # 尋ねられた直後に「83日 18月」と聞き違えた会員番号
        t = toks("会員番号 を お願い いたします 。 映像 83日 18月 です")
        self.assertEqual(masked_words(t, detect_m2(t)), ["83日", "18月"])

    def test_possible_date_still_excluded(self):
        t = toks("会員番号 の 件 で 、 12月 31日 に お届け")
        self.assertEqual(detect_m2(t), set())

    def test_dev_offset_falls_back_to_other_conditions(self):
        root = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(root / "scripts"))
        import mask_audio as script
        orig = script.asr_dir
        try:
            # 「認識した」のは clean16 だけ：tel8 は止まらずにそれで代用する
            script.asr_dir = lambda e, d, c: orig("a-general", d, "clean16") if c == "clean16" \
                else Path(tempfile.mkdtemp())
            off, used = script.dev_offset("a2-ja-general", "tel8")
            self.assertEqual(used, ["clean16"])
            self.assertEqual(off, script.dev_offset("a-general", "clean16")[0])
        finally:
            script.asr_dir = orig


class KatakanaDigits(unittest.TestCase):
    """E2E は聞き違えた数字の読みをカタカナで書き、ほかのかなとつなげる。
    call_036（E2E、clean16）：070-3424-7359 →「マルナカ 霊園 。 サンシニオン の ナサンゴク」。"""
    PHONE = {"text": "070-3424-7359", "value": "070-3424-7359"}

    def test_digits_counted_from_a_part_of_the_word(self):
        from piiguard.detect import katakana_digits
        self.assertEqual(katakana_digits("サンシニオン"), 3)  # 3 4 2 ＋ オン
        self.assertEqual(katakana_digits("ナサンゴク"), 3)    # ナ ＋ 3 5 9

    def test_loanwords_with_one_digit_reading_are_not_digits(self):
        from piiguard.detect import katakana_digits
        for w in ("サンプル", "マルチ", "カード", "プラン", "カスタマーセンター", "マルナカ"):
            self.assertEqual(katakana_digits(w), 0, w)

    def test_e2e_phone_number_is_masked(self):
        t = toks("番号 を お願い いたし ます 。 マルナカ 霊園 。 サンシニオン/_ の ナサンゴク/_ です 。")
        self.assertEqual(masked_words(t, detect_m2(t)), ["サンシニオン", "の", "ナサンゴク"])
        self.assertEqual(masked_words(t, METHODS["M2ns"](t)), ["サンシニオン", "の", "ナサンゴク"])

    def test_evaluator_counts_it_from_written_alone(self):
        for w in ("サンシニオン", "ナサンゴク"):
            self.assertTrue(is_informative(toks(w + "/_")[0], self.PHONE, use_spoken=False), w)
        # 値にない数字や、1桁だけのものは漏れではない
        self.assertFalse(is_informative(toks("サンシニオン/_")[0], {"text": "090-1111-5555"}, use_spoken=False))
        self.assertFalse(is_informative(toks("サンプル/_")[0], self.PHONE, use_spoken=False))


class E2ESpans(unittest.TestCase):
    """E2E は読み上げた住所や1文字ずつ言ったメールの途中に自信のある「。」を入れ、
    電話番号の「090」を「マルクレ」と書く（E2E の clean16 の認識結果から）。"""

    def test_period_inside_an_address_does_not_end_it(self):
        t = toks("新しい 住所 は 大阪 府 。 大阪 市 、 帰宅 、 天満 1 - 11 - 5 です 。 かしこまり まし た 。")
        self.assertEqual(masked_words(t, detect_m2(t)),
                         ["大阪", "府", "大阪", "市", "帰宅", "天満", "1", "-", "11", "-", "5"])
        # 1語後の地名でも続いているとみなす（「。 大名 。 1 丁目」）
        t = toks("住所 は 福岡 市 中央 区 。 大名 。 1 丁目 18 番 12 号 です 。")
        self.assertIn("大名", masked_words(t, detect_m2(t)))

    def test_period_before_the_next_sentence_ends_an_address(self):
        t = toks("住所 は 大阪 府 大阪 市 。 かしこまり まし た 。 では 明日 発送 し ます")
        self.assertEqual(masked_words(t, detect_m2(t)), ["大阪", "府", "大阪", "市"])

    def test_period_inside_a_spelled_email_does_not_end_it(self):
        t = toks("メールアドレス は T 、 A 、 N 、 A 。 K 。 ええ 。 M A @ example . jp です 。 他 に")
        got = masked_words(t, detect_m2(t))
        for w in ("K", "ええ", "M"):
            self.assertIn(w, got)
        self.assertNotIn("他", got)

    def test_period_then_a_reply_ends_an_email(self):
        t = toks("メールアドレス は M A 。 他 に ご 不明 な 点 は")
        self.assertEqual(masked_words(t, detect_m2(t)), ["M", "A"])

    def test_two_digit_katakana_word_leading_a_number(self):
        t = toks("復唱 いたし ます 。 マルクレ/_ の 6 0 8 2 2 7 5 1 で よろしい")
        self.assertEqual(masked_words(t, detect_m2(t))[:2], ["マルクレ", "の"])
        # 単独か、数字でないものの前なら語（「サンクル」＝サンプル）
        t = toks("サンクル/_ 通販 で ござい ます 。 マルクレ/_ です")
        self.assertEqual(masked_words(t, detect_m2(t)), [])


if __name__ == "__main__":
    unittest.main()
