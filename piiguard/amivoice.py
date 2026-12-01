"""AmiVoice の同期 HTTP API のクライアント。"""
import os
import sys
from pathlib import Path

import requests

from .paths import ROOT

ENDPOINT_NOLOG = "https://acp-api.amivoice.com/v1/nolog/recognize"
ENDPOINT_LOG = "https://acp-api.amivoice.com/v1/recognize"
# 同期 HTTP インターフェースが1リクエストで受け付ける音声の上限（AmiVoice のマニュアルの
# 「制限事項」）：16 kHz・16ビット・モノラルで約8.7分、8 kHz で17分。これより長い
# 録音には非同期 HTTP インターフェースが要るが、このクライアントは実装していない。
SYNC_MAX_BYTES = 16_777_215


def load_appkey() -> str:
    """AMIVOICE_APPKEY を環境変数、カレントディレクトリの .env、リポジトリの .env の順に探す
    （リポジトリの .env が見つかるのは editable でインストールしたときだけ）。"""
    key = os.environ.get("AMIVOICE_APPKEY")
    for env in dict.fromkeys([Path.cwd() / ".env", ROOT / ".env"]):
        if key:
            break
        if env.exists():
            # utf-8-sig：Windows で作った .env の先頭の BOM を読み飛ばす（残ると1行目が読めない）
            for line in env.read_text(encoding="utf-8-sig").splitlines():
                if line.startswith("AMIVOICE_APPKEY="):
                    key = line.split("=", 1)[1].strip().strip('"')
    if not key:
        sys.exit("AMIVOICE_APPKEY is not set (environment, .env in the current directory, "
                 "or .env in the repository)")
    return key


def normalize_engine(engine: str) -> str:
    return engine if engine.startswith("-") else "-" + engine


def check_size(wav: Path) -> None:
    """ファイルが同期 API の上限を超えていれば、（有料の）リクエストの前に失敗させる。"""
    size = wav.stat().st_size
    if size > SYNC_MAX_BYTES:
        raise ValueError(f"{wav}: {size:,} bytes is over the sync API limit ({SYNC_MAX_BYTES:,} bytes); "
                         "split the recording or use the async HTTP interface")


def recognize(wav: Path, engine: str, appkey: str, log: bool = False, timeout: int = 300) -> dict:
    """WAV を1つ POST して JSON の応答を返す（エラーは `code` で確かめる）。"""
    check_size(wav)
    with wav.open("rb") as f:
        r = requests.post(
            ENDPOINT_LOG if log else ENDPOINT_NOLOG,
            data={"u": appkey, "d": f"grammarFileNames={normalize_engine(engine)}"},
            files={"a": (wav.name, f, "audio/wav")},
            timeout=timeout,
        )
    r.raise_for_status()
    return r.json()
