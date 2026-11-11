"""各データセットの置き場所と、その認識結果の置き場所。

データセット：
  calls    data/calls    開発用データ（ルールはこれを見て調整した）
  heldout  data/heldout  テスト用データ（言い回しを変えたもの）：固定したルールでだけ評価する
                         （scripts/freeze.py）

認識結果：calls は out/asr/<engine>/<cond>（もともとの配置）、
ほかのデータセットは out/asr/<engine>/<dataset>_<cond>。セットが1つのディレクトリに
混ざることはない。
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ("calls", "heldout")
DEV_IDS = ("call_001", "call_002")  # ルールの開発とオフセットの較正に使った通話


def data_dir(dataset: str) -> Path:
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r} (choose from {DATASETS})")
    return ROOT / "data" / dataset


def labels_dir(dataset: str) -> Path:
    return data_dir(dataset) / "labels"


def asr_name(dataset: str, cond: str) -> str:
    return cond if dataset == "calls" else f"{dataset}_{cond}"


def asr_dir(engine: str, dataset: str, cond: str) -> Path:
    return ROOT / "out" / "asr" / engine.lstrip("-") / asr_name(dataset, cond)
