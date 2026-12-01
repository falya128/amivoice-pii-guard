# 評価のパイプライン

README の「パイプライン」の詳細です。用語（Hybrid / E2E、M0〜M3、音声の条件、開発用データ・テスト用データ）は README の「用語」を参照してください。

評価用のデータを作り、文字起こしし、評価するまでの手順です。各スクリプトは `--data heldout` でテスト用データを扱います（既定は開発用データ。ただし `report.py` だけは既定がテスト用データで、開発用データは `--data calls`）。

番号に ' が付いた手順（3'・5'）は、同じ番号の手順の後に行う補助の手順です。

| 手順 | コマンド | 出力 |
|---|---|---|
| 1. 通話の原稿を作る | `python scripts/gen_scripts.py`（テスト用データは `gen_heldout.py`） | `data/<data>/calls.jsonl` |
| 2. 音声を合成する（正解ラベルつき） | `python scripts/synth.py --backend mix` | `data/<data>/clean16/*.wav`、`labels/*.json` |
| 3. 電話音質・雑音ありの版を作る | `python scripts/degrade.py` | `data/<data>/{tel8,tel8_snr10,tel8_snr5}/` |
| 3'. 音声のハッシュ値を記録する | `python scripts/manifest.py`（照合は `--check`） | `data/<data>/audio_sha256.json` |
| 4. まとめて文字起こしする（API 課金あり） | `python scripts/run_asr.py --cond tel8 [--dry-run]` | `out/asr/<engine>/<cond>/` |
| 5. テキスト側の評価（M0〜M3） | `python scripts/evaluate.py --cond tel8` | `out/eval/<engine>__<cond>.json`（手法を絞るか θ を変えると `…__M3_theta0.5.json` のように別ファイル） |
| 5'. 漏れの判定を人が確かめる | `python scripts/review.py --cond tel8 --method M2 --ask`（一覧を書き出し、1件ずつ 1 / 0 を尋ねる。`--ask` なしなら、TSV の「漏れ」の列に書き込んでから、もう一度実行） | `data/<data>/review/<engine>__<cond>__<method>.tsv`、`out/eval/review__<engine>__<cond>__<method>.json` |
| 6. マスク漏れの一覧 | `python scripts/leaks.py --cond tel8 --method M2` | 画面に表示 |
| 7. 音声のマスク | `python scripts/mask_audio.py --cond tel8 --method M2 --offset dev --audio-cond clean16` | `out/masked/<engine>/<cond>/<method>_<mode>_guard-<guard>[_on_<audio-cond>]/`（設定は同じフォルダの `_meta.json`）、指標は `out/eval/mask__<engine>__<cond>__<フォルダ名>.json` |
| 8. マスクした録音をもう一度文字起こしする（API 課金あり） | `python scripts/run_asr.py --wav-dir out/masked/a-general/tel8/M2_gapfill_guard-context_on_clean16 --out-name tel8__M2_gapfill_guard-context_on_clean16` | `out/asr/<engine>/<out-name>/` |
| 9. マスク後に残った割合の評価 | `python scripts/residual.py --cond clean16 --name tel8__M2_gapfill_guard-context_on_clean16` | `out/eval/residual__<engine>__<name>.json` |
| 10. 結果の表 | `python scripts/report.py --data heldout --out results_table.md` | `out/eval/` の JSON を読み（計算し直さない）、主な指標の表を Markdown で出す。まだない結果は（未）、一部の通話だけの結果には通話数、固定していないルールで出したテスト用データの数値には ⚠ が付く |

- 手順2の `mix` は、奇数番の通話を VOICEVOX（`127.0.0.1:50021` で起動しておく）、偶数番を SAPI（Haruka）で合成します。VOICEVOX が必要なのに起動していなければ止まります。
- 手順3の `--ids` で、一部の通話だけを作り直せます（雑音の材料には、ほかの全通話を使います）。
- 手順3'：WAV はリポジトリに含めていません。合成音声はエンジンのバージョンや OS の音声で変わり、雑音ありの版はその時点のほかの通話の音声から作るので、作り直すと同じ音声になるとは限りません。`audio_sha256.json` は、コミットした認識結果がどの音声から作られたかの記録で、`--check` で手元の音声と照合できます。`synth.py` はラベルにも音声合成のバージョンと WAV のハッシュ値を書きます。
- `run_asr.py` は済んだファイルを飛ばすので、途中で止まっても、もう一度実行すれば続きから進みます。作り直したい通話は、結果の JSON を消してから実行してください。`--dry-run` で、音声の分数（料金の目安）と、API の上限を超えるファイルを表示します。
- 手順7の出力フォルダ名の `<mode>` は `--mode` の値です（`token`：単語の区間だけをマスク、`gapfill`：隣の単語までのすき間もマスク。既定は `gapfill`）。ビープ音の代わりに無音にするときは `--fill mute` を付けます（既定は `beep`）。
- 手順7の `--audio-cond` は、`--cond` の文字起こしから決めたマスク区間を、別の条件の音声に当てます（時刻はどの条件でも同じ）。もう一度文字起こしして確かめるときは、区間を clean16 の音声に当てたものを使います。雑音ありの条件で決めた区間で clean16 をマスクして文字起こしすると、「よく聞こえる人にも PII が残っていないか」を確かめられます。雑音ありの条件の音声をマスクして、そのまま文字起こしすると、雑音で聞き取れなかった区間まで「消せた」と数えてしまいます。
- 手順9の `--cond` は、マスク前の比較対象です。clean16 に当てた音声を文字起こししたなら `clean16` を渡します。
- 手順5'（テスト用データの M2 で使う）は、自動の判定では漏れなしとなった PII 区間のうち、マスクされずに残った単語がある区間を一覧にします。人が「その単語から値の一部を読み取れるか」を判断して書き込みます（基準は `scripts/review.py` の冒頭）。一覧は、書き込んだ判定を残したまま作り直せます。
- 認識結果の置き場所は、開発用データが `out/asr/<engine>/<cond>/`、テスト用データが `out/asr/<engine>/heldout_<cond>/` です。
- 認識結果（`out/asr/`）はリポジトリに含めます（API の課金で作ったもので、データはすべて架空）。`out/` のほかのフォルダと音声は含めません。
- 1ファイルだけ試すときは `python scripts/probe.py [--engine a2-ja-general] file.wav` を使います。単語ごとの表記・読み・信頼度・時刻を表示します。

## clone した直後にできる手順

clone した直後は、認識結果（`out/asr/`）とラベルはありますが、合成した音声（WAV）はありません。

- 手順5（テキスト側の評価）・6（マスク漏れの一覧）・10（結果の表）は、API も音声も使わずにできます。テキスト側の評価の数値がそのまま出ます（新しい環境で、元の環境と同じ値になることを確かめました）。手順10は手順5の結果を読むので、先に手順5を条件ごとに実行してください。
- 手順7（音声のマスク）・9（マスク後に残った割合）・CLI・Web UI と、`manifest.py --check`（手元の音声が、コミットした文字起こしの元になった音声と同じかの照合）には、音声（WAV）が必要です。先に手順2・3で開発用データの音声を合成するか、自分の WAV（と APPKEY）を使います。手順2には Windows（SAPI の Haruka）と VOICEVOX が必要です。合成した音声は、元の音声と同じになるとは限りません（手順3'）。
- 手順4・8は API を呼びます（課金あり）。
