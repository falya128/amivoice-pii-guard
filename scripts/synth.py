"""calls.jsonl を、個人情報の正解の時刻付きで 16 kHz の WAV に合成する。

区間ごとに別々に合成し、前後の無音を切り詰めてつなぐので、個人情報の各区間の
正確なサンプル範囲がわかる。

合成の方式：
  sapi      SAPI（Microsoft Haruka）。
  voicevox  http://127.0.0.1:50021 の VOICEVOX エンジン（VOICEVOX のアプリを起動しておく）。
  mix       奇数番の通話 → voicevox、偶数番の通話 → sapi（VOICEVOX が動いていなければ止まる）。

使い方：python scripts/synth.py [--data calls|heldout] [--backend mix] [--ids call_001 call_002]
出力：data/<data>/clean16/<id>.wav、data/<data>/labels/<id>.json
      （ラベルには TTS のバージョンと WAV の sha256 も記録する）
その後 scripts/degrade.py を流し、続けて scripts/manifest.py で全 WAV のハッシュを記録する。
"""
import argparse
import hashlib
import json
import platform
import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import requests

from piiguard.audio import read_wav, write_wav
from piiguard.paths import DATASETS, data_dir

CALLS = data_dir("calls")  # main() で --data に置き換える
SR = 16000
VOICEVOX = "http://127.0.0.1:50021"
# 大人の自然な声だけ（ロボット・子ども・キャラクター性の強い声は除く）。
# 音声を使う場所ではどこでも、使った話者を「VOICEVOX:<名前>」とクレジットする。
VOICEVOX_ALLOW = [
    "四国めたん", "春日部つむぎ", "雨晴はう", "冥鳴ひまり", "九州そら", "もち子さん", "No.7", "東北イタコ",
    "玄野武宏", "青山龍星", "剣崎雌雄", "雀松朱司", "麒ヶ島宗麟",
]

SAPI_PS = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$jobs = [System.IO.File]::ReadAllText('{jobs}', [System.Text.Encoding]::UTF8) | ConvertFrom-Json
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice('Microsoft Haruka Desktop')
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
foreach ($j in $jobs) {{
  $s.Rate = [int]$j.rate
  $s.SetOutputToWaveFile($j.path, $fmt)
  $s.Speak($j.text)
}}
$s.SetOutputToNull()
$s.Dispose()
"""


# ---------------------------------------------------------------- 合成の方式
def voicevox_up() -> bool:
    try:
        return requests.get(f"{VOICEVOX}/version", timeout=2).ok
    except requests.RequestException:
        return False


def voicevox_version() -> str | None:
    try:
        r = requests.get(f"{VOICEVOX}/version", timeout=2)
        return r.json() if r.ok else None
    except (requests.RequestException, ValueError):
        return None


def voicevox_styles() -> list[dict]:
    """インストールされた各話者のノーマルのスタイル：[{name, style_id}]。"""
    out = []
    for sp in requests.get(f"{VOICEVOX}/speakers", timeout=10).json():
        if sp["name"] not in VOICEVOX_ALLOW:
            continue
        st = next((s for s in sp["styles"] if s["name"] == "ノーマル"), sp["styles"][0])
        out.append({"name": sp["name"], "style": st["name"], "style_id": st["id"]})
    return out


def synth_sapi(texts: list[str], rates: list[int], tmp: Path) -> list[np.ndarray]:
    jobs = [{"path": str(tmp / f"seg{i:03d}.wav"), "text": t, "rate": r}
            for i, (t, r) in enumerate(zip(texts, rates))]
    jf = tmp / "jobs.json"
    jf.write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf-8")
    subprocess.run(["powershell", "-NoProfile", "-Command", SAPI_PS.format(jobs=jf)], check=True)
    segs = []
    for j in jobs:
        x, sr = read_wav(Path(j["path"]))
        assert sr == SR
        segs.append(x)
    return segs


def synth_voicevox(text: str, voice: dict) -> np.ndarray:
    q = requests.post(f"{VOICEVOX}/audio_query",
                      params={"text": text, "speaker": voice["style_id"]}, timeout=60).json()
    q.update(speedScale=voice["speed"], intonationScale=voice["intonation"],
             pitchScale=voice["pitch"], prePhonemeLength=0.05, postPhonemeLength=0.05,
             outputSamplingRate=SR, outputStereo=False)
    r = requests.post(f"{VOICEVOX}/synthesis", params={"speaker": voice["style_id"]},
                      json=q, timeout=120)
    r.raise_for_status()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(r.content)
    x, sr = read_wav(Path(f.name))
    Path(f.name).unlink()
    assert sr == SR
    return x


# ---------------------------------------------------------------- 組み立て
def trim(x: np.ndarray, thresh_db: float = -45.0, margin_ms: int = 30) -> np.ndarray:
    frame = SR // 100  # 10ミリ秒
    n = len(x) // frame
    if n == 0:
        return x
    rms = np.sqrt((x[: n * frame].reshape(n, frame) ** 2).mean(axis=1) + 1e-12)
    active = np.where(20 * np.log10(rms) > thresh_db)[0]
    if len(active) == 0:
        return x[:0]
    m = margin_ms * SR // 1000
    a = max(0, active[0] * frame - m)
    b = min(len(x), (active[-1] + 1) * frame + m)
    return x[a:b]


def silence(ms: float) -> np.ndarray:
    return np.zeros(int(SR * ms / 1000), dtype=np.float32)


def assign_voices(rng: random.Random, backend: str, styles: list[dict]) -> dict:
    if backend == "sapi":
        return {"op": {"backend": "sapi", "name": "Microsoft Haruka", "rate": rng.choice([0, 1])},
                "cust": {"backend": "sapi", "name": "Microsoft Haruka", "rate": rng.randint(-2, 3)}}
    op_s, cu_s = rng.sample(styles, 2)
    mk = lambda s, speed: {"backend": "voicevox", "name": s["name"], "style": s["style"],
                           "style_id": s["style_id"], "speed": speed,
                           "intonation": round(rng.uniform(0.9, 1.3), 2),
                           "pitch": round(rng.uniform(-0.03, 0.03), 3)}
    return {"op": mk(op_s, round(rng.uniform(1.0, 1.1), 2)),
            "cust": mk(cu_s, round(rng.uniform(0.9, 1.3), 2))}


def synth_call(call: dict, backend: str, styles: list[dict], seed: int, env: dict) -> None:
    rng = random.Random(f"{seed}:{call['id']}")
    voices = assign_voices(rng, backend, styles)
    flat = [(ti, t["spk"], s) for ti, t in enumerate(call["turns"]) for s in t["segs"]]

    if backend == "sapi":
        with tempfile.TemporaryDirectory() as tmp:
            audio = synth_sapi([s["tts"] for _, _, s in flat],
                               [voices[spk]["rate"] for _, spk, _ in flat], Path(tmp))
    else:
        audio = [synth_voicevox(s["tts"], voices[spk]) for _, spk, s in flat]

    pieces, labels, pos = [silence(300)], [], int(SR * 0.3)
    prev_turn = None
    for (ti, spk, seg), x in zip(flat, audio):
        x = trim(x)
        if prev_turn is not None:
            gap = silence(rng.uniform(350, 800) if ti != prev_turn else rng.uniform(40, 160))
            pieces.append(gap)
            pos += len(gap)
        start = pos
        pieces.append(x)
        pos += len(x)
        prev_turn = ti
        lab = {"turn": ti, "spk": spk, "kind": seg["kind"], "text": seg["text"],
               "start_ms": round(start * 1000 / SR), "end_ms": round(pos * 1000 / SR)}
        for k in ("type", "value", "alts", "style"):
            if k in seg:
                lab[k] = seg[k]
        labels.append(lab)
    pieces.append(silence(500))
    y = np.concatenate(pieces)
    peak = np.abs(y).max()
    if peak > 0:
        y = y * (0.9 / peak)

    wav = CALLS / "clean16" / f"{call['id']}.wav"
    write_wav(wav, y, SR)
    # TTS の出力はエンジンのバージョンと OS の音声に依存するので、両方と結果のハッシュを
    # 記録する：流し直して別のハッシュになったら、この音声は再現できていない
    tts = {"voicevox_version": env["voicevox_version"]} if backend == "voicevox" else {"os": env["os"]}
    meta = {"id": call["id"], "scenario": call["scenario"], "backend": backend, "voices": voices,
            "tts": tts, "sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
            "duration_ms": round(len(y) * 1000 / SR), "segments": labels}
    lp = CALLS / "labels" / f"{call['id']}.json"
    lp.parent.mkdir(parents=True, exist_ok=True)
    lp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{call['id']}  {backend:<9}{meta['duration_ms'] / 1000:6.1f}s  "
          f"op={voices['op']['name']} cust={voices['cust']['name']}")


def is_odd(call_id: str) -> bool:
    return int(call_id.split("_")[1]) % 2 == 1


def main() -> None:
    global CALLS
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=DATASETS, default="calls", help="dataset under data/")
    ap.add_argument("--backend", choices=["sapi", "voicevox", "mix"], default="mix")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--seed", type=int, default=20261107)
    args = ap.parse_args()
    CALLS = data_dir(args.data)

    calls = [json.loads(l) for l in (CALLS / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    if args.ids:
        calls = [c for c in calls if c["id"] in args.ids]

    vv = voicevox_up()
    # mix では奇数番の通話に VOICEVOX が要る：SAPI で代用すると知らないうちに
    # データセットが変わってしまうので、代わりに止める
    needs_vv = args.backend == "voicevox" or (args.backend == "mix" and any(is_odd(c["id"]) for c in calls))
    if needs_vv and not vv:
        raise SystemExit("VOICEVOX engine is not running on :50021 (start the VOICEVOX app)")
    styles = voicevox_styles() if vv else []
    env = {"voicevox_version": voicevox_version() if vv else None, "os": platform.platform()}

    total = 0.0
    for i, call in enumerate(calls):
        b = args.backend
        if b == "mix":
            b = "voicevox" if is_odd(call["id"]) else "sapi"
        synth_call(call, b, styles, args.seed, env)
        total += json.loads((CALLS / "labels" / f"{call['id']}.json").read_text(encoding="utf-8"))["duration_ms"]
    print(f"total {total / 60000:.1f} min")


if __name__ == "__main__":
    main()
