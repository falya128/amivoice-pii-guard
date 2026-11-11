"""WAV の読み書き（16ビット PCM）。CLI とデータのスクリプトで共有する。"""
import wave
from pathlib import Path

import numpy as np


def wav_info(path: Path) -> tuple[int, int, int]:
    """（サンプリングレート, チャンネル数, 1サンプルのバイト数）。サンプルは読まない。"""
    with wave.open(str(path), "rb") as w:
        return w.getframerate(), w.getnchannels(), w.getsampwidth()


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """[-1, 1] の浮動小数のサンプルとサンプリングレート。複数のチャンネルは平均して1つにする。"""
    with wave.open(str(path), "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"{path}: expected 16-bit PCM WAV, got {sw * 8}-bit")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    """モノラルの16ビット PCM で書き出す。親ディレクトリも作る。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.clip(np.round(x * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(y.tobytes())


def duration_s(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()
