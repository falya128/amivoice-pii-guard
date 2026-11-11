"""data/calls/clean16/*.wav から、電話品質・雑音ありの版を作る。

条件（時刻は変えないので、正解ラベルはそのまま使える）：
  clean16      合成したまま（16 kHz）
  tel8         300〜3400 Hz の帯域通過 → 8 kHz → G.711 μ-law で符号化・復号
  tel8_snr10   ざわめき（ほかの通話の声を重ねたもの）＋ピンクノイズを SNR 10 dB で足し、その後 tel8 の処理
  tel8_snr5    同じく SNR 5 dB（0 dB も試したが認識が崩れるので外した）

ざわめきはセット内の *ほかの* 通話4本を重ねて作る（開始位置はランダム）。そのため
雑音ありのファイルは、*作った時点の* ほかの通話の clean16 の音声に依存する。
一部の通話だけ作り直す（--ids）と、ほかの通話の雑音は古い音声から作ったままになる。
data/<data>/audio_sha256.json（scripts/manifest.py）が、認識結果がどの音声から
作られたかを正確に記録する。

使い方：python scripts/degrade.py [--data calls|heldout] [--conds tel8 tel8_snr10 tel8_snr5] [--ids ...]
出力：data/<data>/<cond>/<id>.wav（16ビット PCM）
"""
import argparse

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

from piiguard.audio import read_wav, write_wav
from piiguard.paths import DATASETS, data_dir

SR = 16000
MU = 255.0


def mulaw_roundtrip(x: np.ndarray) -> np.ndarray:
    """8ビットの μ-law 量子化（G.711 相当）と、その逆変換。"""
    x = np.clip(x, -1.0, 1.0)
    y = np.sign(x) * np.log1p(MU * np.abs(x)) / np.log1p(MU)
    q = np.round((y + 1) / 2 * 255) / 255 * 2 - 1
    return np.sign(q) * ((1 + MU) ** np.abs(q) - 1) / MU


def telephone(x: np.ndarray) -> np.ndarray:
    sos = butter(4, [300, 3400], btype="bandpass", fs=SR, output="sos")
    y = resample_poly(sosfilt(sos, x), 1, 2)
    return mulaw_roundtrip(y).astype(np.float32)


def active_rms(x: np.ndarray) -> float:
    frame = SR // 50
    n = len(x) // frame
    e = (x[: n * frame].reshape(n, frame) ** 2).mean(axis=1)
    act = e[e > e.max() * 1e-3]
    return float(np.sqrt(act.mean()))


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1 / SR)
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / np.sqrt(np.maximum(f, 20))
    p = np.fft.irfft(spec, n)
    return (p / p.std()).astype(np.float32)


def babble(n: int, others: list[np.ndarray], rng: np.random.Generator, talkers: int = 4) -> np.ndarray:
    out = np.zeros(n, dtype=np.float32)
    for i in rng.choice(len(others), size=min(talkers, len(others)), replace=False):
        src = others[i]
        src = np.tile(src, int(np.ceil((n + len(src)) / len(src))))
        off = rng.integers(0, len(others[i]))
        out += src[off: off + n] / (others[i].std() + 1e-9)
    return out / (out.std() + 1e-9)


def add_noise(x, others, snr_db, rng):
    noise = 0.8 * babble(len(x), others, rng) + 0.2 * pink(len(x), rng)
    noise *= active_rms(x) / (noise.std() * 10 ** (snr_db / 20))
    y = x + noise
    return y / max(1.0, np.abs(y).max() / 0.95)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=DATASETS, default="calls", help="dataset under data/")
    ap.add_argument("--conds", nargs="*", default=["tel8", "tel8_snr10", "tel8_snr5"])
    ap.add_argument("--ids", nargs="*", help="only write these calls (babble still uses all others)")
    ap.add_argument("--seed", type=int, default=20261107)
    args = ap.parse_args()
    calls = data_dir(args.data)

    wavs = sorted((calls / "clean16").glob("*.wav"))
    clean = {w.stem: read_wav(w)[0] for w in wavs}
    targets = [w for w in wavs if not args.ids or w.stem in args.ids]
    for cond in args.conds:
        snr = None if cond == "tel8" else float(cond.split("snr")[1])
        for w in targets:
            rng = np.random.default_rng([args.seed, int(w.stem.split("_")[1]), int(snr or 99)])
            x = clean[w.stem]
            if snr is not None:
                others = [v for k, v in clean.items() if k != w.stem]
                x = add_noise(x, others, snr, rng)
            write_wav(calls / cond / w.name, telephone(x), SR // 2)
        print(f"{cond}: {len(targets)} files")


if __name__ == "__main__":
    main()
