"""ルールの固定：何をマスクするか、どう採点するかを決めるコードの記録。

テスト用データがテストになるのは、最初に採点した後にルールを変えていないときだけ。
`python scripts/freeze.py` は rules_freeze.json（下のファイルの sha256）を書き出す。
評価のたびに今のハッシュを記録して、まだ一致しているかを示し、テスト用データの採点で
一致していなければ目立つ警告を出す。
"""
import hashlib
import json

from .paths import ROOT

# 何をマスクするか（detect、mask_audio、tokens）、どう採点するか（evaluate と採点の
# スクリプト4つ：マスク後に読み取れた割合と音声のコストは scripts/ で計算し、自動の判定で読めない漏れは
# review.py で人が確かめる）、音声の読み書き（audio：声が出ている部分の判定とマスクした音声）、
# どの通話でオフセットを較正するか（paths.DEV_IDS）
RULE_FILES = ("piiguard/detect.py", "piiguard/mask_audio.py", "piiguard/evaluate.py", "piiguard/tokens.py",
              "piiguard/paths.py", "piiguard/audio.py", "scripts/evaluate.py", "scripts/mask_audio.py",
              "scripts/residual.py", "scripts/review.py")
FREEZE_FILE = ROOT / "rules_freeze.json"


def rule_hashes() -> dict[str, str]:
    """ルールのファイルそれぞれの sha256。改行は LF に揃える（チェックアウトの設定で改行コードが変わることがある）。"""
    return {f: hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for f in RULE_FILES}


def status() -> dict:
    """{"state": "frozen" | "not frozen" | "changed", "changed": [...], "hashes": {...}}"""
    now = rule_hashes()
    if not FREEZE_FILE.exists():
        return {"state": "not frozen", "changed": [], "hashes": now}
    ref = json.loads(FREEZE_FILE.read_text(encoding="utf-8"))["hashes"]
    changed = sorted(f for f in set(ref) | set(now) if ref.get(f) != now.get(f))
    return {"state": "changed" if changed else "frozen", "changed": changed, "hashes": now}


def check(dataset: str) -> dict:
    """状態を返す。テスト用データを固定したものでないルールで採点するときは、
    警告として表示する。"""
    st = status()
    if dataset == "heldout" and st["state"] != "frozen":
        detail = f" ({', '.join(st['changed'])})" if st["changed"] else ""
        print(f"WARNING: scoring the held-out (test) set with rules that are {st['state']}{detail}. "
              "These numbers are not a test result.")
    return st
