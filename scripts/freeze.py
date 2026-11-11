"""テスト用データを採点する前に、ルールを固定する。

使い方：
  python scripts/freeze.py            rules_freeze.json を書き出す（上書きはしない）
  python scripts/freeze.py --check    ルールのファイルがまだそれと一致しているかを示す
rules_freeze.json は、それが記録するコードと一緒にコミットする（いつ固定したかはコミットと push の時刻で示す）。対象のファイルは piiguard/freeze.py を参照。
"""
import argparse
import json
import sys

from piiguard.freeze import FREEZE_FILE, rule_hashes, status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare instead of writing")
    ap.add_argument("--force", action="store_true", help="overwrite an existing freeze (it is no longer a test then)")
    args = ap.parse_args()
    if args.check:
        st = status()
        print(f"rules: {st['state']}" + (f" ({', '.join(st['changed'])})" if st["changed"] else ""))
        sys.exit(0 if st["state"] == "frozen" else 1)
    if FREEZE_FILE.exists() and not args.force:
        sys.exit(f"{FREEZE_FILE.name} exists; the rules are already frozen (--force to refreeze)")
    FREEZE_FILE.write_text(json.dumps({"hashes": rule_hashes()}, indent=1) + "\n",
                           encoding="utf-8", newline="\n")
    print(f"froze {len(rule_hashes())} files -> {FREEZE_FILE.name}")


if __name__ == "__main__":
    main()
