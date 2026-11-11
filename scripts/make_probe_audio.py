"""予備調査用の WAV（架空の個人情報の読み上げ）を SAPI の TTS で作る。

data/probe/<id>_16k.wav と <id>_8k.wav（16ビット・モノラルの PCM）を書き出す。
使い方：python scripts/make_probe_audio.py
"""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "probe"

# 値はすべて架空。数字の文字列（読み方は TTS が決める）と、かなで書いたもの
# （かけてきた人が使う「数字を1桁ずつ読む」言い方を強制する）を混ぜる。
PROBES = {
    "tel_digits": "お電話番号は、090-1234-5678です。",
    "tel_kana": "お電話番号は、ぜろきゅうぜろ、いちにいさんよん、ごーろくななはち、です。",
    "card_kana": "カード番号は、よんいちいちいち、いちにいさんよん、ごーろくななはち、きゅうぜろいちに、です。",
    "birth": "生年月日は、1985年3月14日です。",
    "zip_member": "郵便番号は、いちにいさんの、よんごーろくなな。会員番号は、エー、いちにいさんよんご、です。",
    "mail": "メールアドレスは、ヤマダ、アットマーク、イグザンプル、ドット、シーオー、ドット、ジェーピーです。",
}

PS_TEMPLATE = r"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice('Microsoft Haruka Desktop')
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo({rate}, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$s.SetOutputToWaveFile('{path}', $fmt)
$s.Speak([System.IO.File]::ReadAllText('{txt}', [System.Text.Encoding]::UTF8))
$s.Dispose()
"""


def synth(text: str, path: Path, rate: int) -> None:
    txt = path.with_suffix(".txt")
    txt.write_text(text, encoding="utf-8")
    ps = PS_TEMPLATE.format(rate=rate, path=str(path), txt=str(txt))
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for pid, text in PROBES.items():
        for rate, tag in ((16000, "16k"), (8000, "8k")):
            synth(text, OUT / f"{pid}_{tag}.wav", rate)
        print(f"{pid}: {text}")


if __name__ == "__main__":
    main()
