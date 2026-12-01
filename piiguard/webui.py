"""ローカルの Web UI：通話をアップロード → マスクした文字起こしと音声 →（任意で）Claude による要約。

  python -m piiguard.webui [--port 8765] [--allow-api]

- 127.0.0.1 でだけ待ち受ける。ページはアップロードしたマスクしていない音声も見せるので、外に公開しない。
- マスクの仕方は CLI（piiguard.pipeline）と同じ：既定は M2、gapfill、--guard context。
- 入力：開発用データのサンプルの通話と保存した認識結果（API なし）、
  アップロードした WAV と保存した AmiVoice の結果 JSON（API なし）、またはアップロードした WAV だけ
  （AmiVoice を呼ぶ。--allow-api を付けて起動したときだけ）。
- 要約：Claude に送るのはマスクした文字起こしだけで、しかもサーバー自身が作ったものだけ
  （ページはテキストではなく id を送る）。通話に「check:」の箇所があれば、利用者がそこを
  聞いたとチェックを入れるまで、サーバーは送るのを断る。
  `pip install -e ".[ui]"`（anthropic パッケージ）と ANTHROPIC_API_KEY（または `ant auth login` のプロファイル）が要る。
"""
import argparse
import base64
import io
import json
import tempfile
import threading
import uuid
import wave
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .amivoice import load_appkey, normalize_engine
from .audio import read_wav, write_wav
from .detect import METHODS
from .mask_audio import GUARDS
from .paths import ROOT
from .pipeline import MaskError, mask_call, recognize_mono

SUMMARY_MODEL = "claude-opus-5-5"
SUMMARY_SYSTEM = """あなたはコールセンターの通話を要約する。入力は通話の文字起こしで、個人情報は「＊＊＊」でマスクしてある。
- マスクされた値を推測・復元しない。「＊＊＊」は「（マスクした値）」のまま扱う。
- 次の見出しで、日本語で簡潔に書く：用件／対応の内容／次のアクション（誰が・いつまでに）／オペレーターの対応で気になった点。
- 文字起こしには認識の誤りがある。意味の通らない箇所は推測で補わず、「聞き取れない箇所あり」と書く。"""
MAX_BODY = 64 * 1024 * 1024  # 16 MB の WAV を base64 にしても収まる

# このサーバーが作ったマスクした結果：id → {"text", "checks"}。要約はこれからだけ作るので、
# ページからマスクしていないテキストを Claude に送ることはできない。
RESULTS: dict[str, dict] = {}
LOCK = threading.Lock()


def samples() -> list[dict]:
    """保存した認識結果がある開発用データの通話（API なしで使える）。"""
    out = []
    for engine_dir in sorted((ROOT / "out" / "asr").glob("*")):
        for cond_dir in sorted(engine_dir.glob("*")):
            wav_dir = ROOT / "data" / "calls" / cond_dir.name
            if not wav_dir.is_dir():
                continue  # マスクした音声をもう一度文字起こしした結果、テスト用データ、…
            for js in sorted(cond_dir.glob("call_*.json")):
                if (wav_dir / f"{js.stem}.wav").exists():
                    out.append({"engine": engine_dir.name, "cond": cond_dir.name, "id": js.stem})
    return out


def wav_b64(x, sr) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "m.wav"
        write_wav(p, x, sr)
        return base64.b64encode(p.read_bytes()).decode("ascii")


def do_mask(req: dict, allow_api: bool) -> dict:
    method = req.get("method", "M2")
    guard = req.get("guard", "context")
    if method not in METHODS or guard not in GUARDS:
        raise MaskError("unknown method or guard")
    engine = req.get("engine") or None
    original = None
    with tempfile.TemporaryDirectory() as tmp:  # アップロードはこのリクエストの間だけ置く
        if "sample" in req:
            s = req["sample"]
            if s not in samples():
                raise MaskError("unknown sample")
            wav = ROOT / "data" / "calls" / s["cond"] / f"{s['id']}.wav"
            result = json.loads((ROOT / "out" / "asr" / s["engine"] / s["cond"] / f"{s['id']}.json")
                                .read_text(encoding="utf-8"))
            engine, saved = s["engine"], False
            original = base64.b64encode(wav.read_bytes()).decode("ascii")
            x, sr = read_wav(wav)
        else:
            wav = Path(tmp) / "upload.wav"
            wav.write_bytes(base64.b64decode(req["wav"]))
            x, sr = read_wav(wav)  # （有料の）リクエストの前に WAV を確かめる（CLI と同じ）
            if req.get("json"):
                # utf-8-sig：Windows で保存した JSON の先頭の BOM を読み飛ばす
                result = json.loads(base64.b64decode(req["json"]).decode("utf-8-sig"))
                saved = True
            elif allow_api:
                engine = normalize_engine(engine or "a-general").lstrip("-")
                result, saved = recognize_mono(wav, engine, note=lambda m: None), False
            else:
                raise MaskError("認識結果の JSON がありません。AmiVoice を呼ぶには --allow-api を付けて起動してください")
    warnings = []
    m = mask_call(x, sr, result, engine=engine, method=method, guard=guard, saved=saved,
                  warn=warnings.append)
    rid = uuid.uuid4().hex
    checks = [{"word": c.word, "t": c.start_ms / 1000} for c in m.checks]
    with LOCK:
        RESULTS[rid] = {"text": m.text, "checks": checks}
    return {"id": rid, "text": m.text, "checks": checks, "warnings": warnings,
            "masked_wav": wav_b64(m.audio, sr), "original_wav": original,
            "intervals": [[round(a / 1000, 2), round(b / 1000, 2)] for a, b in m.intervals],
            "stats": {"engine": m.engine, "method": method, "guard": guard, "offset_ms": m.offset,
                      "tokens": len(m.tokens), "masked_tokens": len(m.masked),
                      "masked_audio_s": round(sum(b - a for a, b in m.intervals) / 1000, 1),
                      "audio_s": round(len(x) / sr, 1)}}


def do_summarize(req: dict) -> dict:
    with LOCK:
        r = RESULTS.get(req.get("id", ""))
    if r is None:
        raise MaskError("先にマスクを実行してください")
    if r["checks"] and not req.get("confirmed"):
        raise PermissionError("確認が必要な箇所があります。音声を聞いて確かめてから送ってください")
    try:
        import anthropic
    except ImportError:
        raise MaskError("要約には anthropic パッケージが要ります（pip install -e '.[ui]'）")
    client = anthropic.Anthropic()
    resp = client.beta.messages.create(
        model=SUMMARY_MODEL,
        max_tokens=16000,
        output_config={"effort": "medium"},
        system=SUMMARY_SYSTEM,
        messages=[{"role": "user", "content": r["text"]}],
        betas=["server-side-fallback-2026-07-01"],
        extra_body={"fallbacks": "default"},  # リクエストが断られたら代わりのモデルで実行し直す
    )
    if resp.stop_reason == "refusal":
        raise MaskError("要約を断られました")
    text = "".join(b.text for b in resp.content if b.type == "text")
    return {"summary": text, "model": resp.model, "sent_chars": len(r["text"])}


def request_problem(host: str | None, ctype: str | None, port: int, post: bool) -> str | None:
    """受け付けないリクエストなら理由を返す。ブラウザで開いたほかのサイトからの呼び出しを断るため：
    Host がこのサーバーの名前でなければ DNS リバインディング、POST の Content-Type が JSON でなければ
    ほかのサイトのフォームや fetch（JSON を送ると、ブラウザが先に OPTIONS で問い合わせ、このサーバーは
    それに答えないので止まる）。"""
    names = {f"127.0.0.1:{port}", f"localhost:{port}"}
    if port == 80:  # 80番では、ブラウザは Host からポートを省く
        names |= {"127.0.0.1", "localhost"}
    if host not in names:
        return "unexpected Host"
    if post and (ctype or "").split(";")[0].strip().lower() != "application/json":
        return "Content-Type must be application/json"
    return None


class Handler(BaseHTTPRequestHandler):
    allow_api = False

    def refused(self, post: bool) -> bool:
        why = request_problem(self.headers.get("Host"), self.headers.get("Content-Type"),
                              self.server.server_address[1], post)
        if why:
            self.send(HTTPStatus.FORBIDDEN, why.encode("utf-8"), "text/plain; charset=utf-8")
        return why is not None

    def send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, code: int, obj) -> None:
        self.send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        if self.refused(post=False):
            return
        if self.path == "/":
            self.send(200, PAGE.replace("__ALLOW_API__", "true" if self.allow_api else "false").encode("utf-8"),
                      "text/html; charset=utf-8")
        elif self.path == "/api/samples":
            self.send_json(200, samples())
        else:
            self.send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            n = -1
        if n < 0:  # 負の値だと本文を読み終わらず、このリクエストの処理が止まる
            self.close_connection = True
            return self.send_json(HTTPStatus.BAD_REQUEST, {"error": "Content-Length が正しくありません"})
        if n > MAX_BODY:
            return self.send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "ファイルが大きすぎます"})
        body = self.rfile.read(n)  # 断るときも読み終えてから返す（読み残すと接続がリセットされる）
        if self.refused(post=True):
            return
        try:
            req = json.loads(body or b"{}")
            if self.path == "/api/mask":
                self.send_json(200, do_mask(req, self.allow_api))
            elif self.path == "/api/summarize":
                self.send_json(200, do_summarize(req))
            else:
                self.send(404, b"not found", "text/plain")
        except PermissionError as e:
            self.send_json(HTTPStatus.CONFLICT, {"error": str(e)})
        except (MaskError, ValueError, KeyError, OSError, EOFError, wave.Error) as e:  # wave.Error：WAV でない
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
        except SystemExit as e:  # APPKEY がない（load_appkey）。捕まえないと応答なしで接続が切れる
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(e.code)})
        except Exception as e:  # 例：anthropic の API のエラー。ページに表示する
            self.send_json(HTTPStatus.BAD_GATEWAY, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, fmt, *args) -> None:  # リクエストの行だけ残し、本文は残さない
        print(f"{self.address_string()} {fmt % args}")


PAGE = r"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PII Guard</title>
<style>
:root{
  --bg:#eef1f4;--rail:#e3e8ee;--surface:#ffffff;--ink:#1b2430;--muted:#5b6675;--line:#d3dae2;
  --redact:#26303c;--accent:#0e6f78;--accent-ink:#ffffff;--warn:#9a4a07;--warn-bg:#fff3e2;--warn-line:#f0c48a;
  --ok:#1d6b3c;--ok-bg:#e7f4ec;--focus:#0e6f78;
}
@media (prefers-color-scheme:dark){:root{
  --bg:#12161c;--rail:#171d25;--surface:#1b222b;--ink:#e6eaf0;--muted:#9aa5b3;--line:#2c3541;
  --redact:#c9d1db;--accent:#43b3bd;--accent-ink:#0d1a1c;--warn:#f2ae5c;--warn-bg:#2b1f10;--warn-line:#6b4a1d;
  --ok:#6fcf97;--ok-bg:#15281d;--focus:#43b3bd;
}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font:15px/1.7 "BIZ UDPGothic","BIZ UDPゴシック","Hiragino Sans","Noto Sans JP",system-ui,sans-serif;
  font-variant-numeric:tabular-nums}
header{display:flex;align-items:baseline;gap:16px;flex-wrap:wrap;padding:20px 28px 16px;border-bottom:1px solid var(--line)}
header h1{margin:0;font-size:22px;letter-spacing:.02em}
header p{margin:0;color:var(--muted);font-size:14px}
.mode{margin-left:auto;font-size:13px;padding:2px 10px;border-radius:999px;border:1px solid var(--line);color:var(--muted)}
.mode.on{border-color:var(--warn-line);color:var(--warn);background:var(--warn-bg)}
.app{display:grid;grid-template-columns:300px minmax(0,1fr);min-height:calc(100vh - 70px)}
aside{background:var(--rail);border-right:1px solid var(--line);padding:22px 22px 32px}
main{padding:22px 28px 48px;max-width:960px}
h2{font-size:16px;margin:0 0 12px}
h3{font-size:14px;margin:22px 0 8px;color:var(--muted);font-weight:normal}
fieldset{border:0;padding:0;margin:0 0 18px}
legend{font-size:13px;color:var(--muted);margin-bottom:6px;padding:0}
.seg{display:flex;background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:3px}
.seg label{flex:1;text-align:center;font-size:13px;padding:6px 4px;border-radius:6px;cursor:pointer}
.seg input{position:absolute;opacity:0;pointer-events:none}
.seg label:has(input:checked){background:var(--ink);color:var(--surface)}
.seg label:has(input:focus-visible){outline:2px solid var(--focus);outline-offset:1px}
.field{display:block;margin:0 0 14px;font-size:13px;color:var(--muted)}
.field select,.field input[type=file]{display:block;width:100%;margin-top:4px;font:inherit;font-size:14px;color:var(--ink)}
select{background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:6px 8px}
.note{font-size:12.5px;color:var(--muted);margin:-6px 0 14px}
button{font:inherit;border:0;border-radius:8px;cursor:pointer}
button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid var(--focus);outline-offset:2px}
.primary{width:100%;background:var(--accent);color:var(--accent-ink);padding:11px 16px;font-weight:bold}
.primary:disabled{opacity:.4;cursor:not-allowed}
.err{color:var(--warn);font-size:13.5px;margin:10px 0 0}
.err:empty{display:none}
.empty{border:1px dashed var(--line);border-radius:10px;padding:48px 24px;color:var(--muted);text-align:center}
.banner{display:flex;gap:12px;align-items:flex-start;border-radius:10px;padding:12px 16px;margin:0 0 22px;border:1px solid}
.banner.warn{background:var(--warn-bg);border-color:var(--warn-line);color:var(--warn)}
.banner.ok{background:var(--ok-bg);border-color:transparent;color:var(--ok)}
.banner b{display:block}
.banner .jump{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.chip{background:var(--surface);color:var(--warn);border:1px solid var(--warn-line);padding:2px 10px;font-size:13px}
.timeline{position:relative;height:46px;background:var(--surface);border:1px solid var(--line);border-radius:8px;overflow:hidden}
.timeline .m{position:absolute;top:10px;bottom:10px;background:var(--redact);border-radius:2px}
.timeline .c{position:absolute;top:0;bottom:0;width:18px;margin-left:-9px;background:none;padding:0;border-radius:0}
.timeline .c::before{content:"";position:absolute;left:8px;top:0;bottom:0;width:2px;background:var(--warn)}
.timeline .c::after{content:"";position:absolute;left:3px;top:0;border:6px solid transparent;border-top:8px solid var(--warn)}
.axis{display:flex;justify-content:space-between;font-size:12px;color:var(--muted);margin-top:4px}
.legend{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:12.5px;color:var(--muted);margin-top:2px}
.legend i{display:inline-block;width:14px;height:8px;vertical-align:middle;margin-right:6px;background:var(--redact);border-radius:2px}
.legend i.w{width:2px;height:12px;background:var(--warn)}
.transcript{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:16px 20px;
  line-height:2;max-height:380px;overflow:auto;max-width:72ch}
.redact{background:var(--redact);color:transparent;border-radius:3px;padding:0 .2em}
dl.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:1px;background:var(--line);
  border:1px solid var(--line);border-radius:10px;overflow:hidden;margin:0}
dl.stats div{background:var(--surface);padding:8px 12px}
dl.stats dt{font-size:12px;color:var(--muted)}
dl.stats dd{margin:0;font-size:15px}
.players{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.players p{margin:4px 0 0;font-size:12.5px;color:var(--muted)}
audio{width:100%}
.send{margin-top:28px;border-top:1px solid var(--line);padding-top:20px}
.confirm{display:flex;gap:10px;align-items:flex-start;margin:0 0 12px;font-size:14px}
.confirm input{margin-top:5px;width:16px;height:16px}
.send .primary{width:auto;padding:11px 22px}
.lock{font-size:13px;color:var(--muted);margin:8px 0 0}
.lock:empty{display:none}
pre#summary{white-space:pre-wrap;background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:16px;margin:14px 0 0}
@media (max-width:760px){
  .app{grid-template-columns:1fr}
  aside{border-right:0;border-bottom:1px solid var(--line);padding:18px 16px}
  main{padding:18px 16px 40px}
  header{padding:16px}
  .players{grid-template-columns:1fr}
  .mode{margin-left:0}
}
</style></head><body>
<header><h1>PII Guard</h1><p>通話の文字起こしと録音から、口頭の個人情報をマスクする。Claude に送るのはマスク済みの文字起こしだけ。</p>
<span class="mode" id="mode"></span></header>
<div class="app">
<aside>
<h2>通話を選ぶ</h2>
<fieldset><legend>音声の入手先</legend><div class="seg">
<label><input type="radio" name="src" value="sample" checked>サンプル</label>
<label><input type="radio" name="src" value="upload">アップロード</label></div></fieldset>
<div id="src-sample"><label class="field">開発用データの通話（API なし）<select id="sample"></select></label></div>
<div id="src-upload" hidden>
<label class="field">通話の WAV（16bit PCM）<input type="file" id="wav" accept=".wav,audio/wav"></label>
<label class="field">AmiVoice の認識結果 JSON（任意）<input type="file" id="json" accept=".json,application/json"></label>
<p class="note" id="api-note"></p></div>
<label class="field">手法<select id="method"><option>M2</option><option>M3</option><option>M2ns</option><option>M1</option><option>M0</option></select></label>
<label class="field">聞き逃した区間のマスク（--guard）<select id="guard"><option value="context">context（既定）</option><option value="all">all</option><option value="off">off</option></select></label>
<button class="primary" id="run">マスクする</button>
<p class="err" id="err1" role="alert"></p>
</aside>
<main>
<div class="empty" id="empty">左で通話を選んで「マスクする」を押すと、ここに結果が出ます。</div>
<section id="result" hidden>
<div id="checks"></div>
<h2>マスクした区間</h2>
<div class="timeline" id="timeline" role="group" aria-label="通話の長さに対する、マスクした区間と確認が必要な箇所"></div>
<div class="axis"><span>0秒</span><span id="dur"></span></div>
<div class="legend"><span><i></i>マスクした区間</span><span><i class="w"></i>確認が必要な箇所（押すと元の音声をその位置から再生）</span></div>
<h3>マスク済みの文字起こし</h3>
<div class="transcript" id="text"></div>
<h3>処理の内容</h3>
<dl class="stats" id="stats"></dl>
<div class="players">
<div><h3>マスク後の音声</h3><audio id="masked" controls></audio><p>声と会話の内容は残るので、マスク後の音声も個人情報のまま。外部には出さない。</p></div>
<div><h3>元の音声（個人情報を含む）</h3><audio id="orig" controls></audio></div>
</div>
<div class="send" id="sum" hidden>
<h2>Claude で要約</h2>
<label class="confirm" id="confirm-wrap" hidden><input type="checkbox" id="confirm"><span>確認が必要な箇所を聞いて、マスク漏れがないことを確かめた</span></label>
<button class="primary" id="summarize">マスク済みの文字起こしを送って要約する</button>
<p class="lock" id="lock"></p>
<p class="err" id="err2" role="alert"></p><pre id="summary" hidden></pre><p class="lock" id="sumnote"></p>
</div>
</section>
</main></div>
<script>
const ALLOW_API = __ALLOW_API__;
const $ = id => document.getElementById(id);
const MARK = "＊＊＊";
let current = null;
$("mode").textContent = ALLOW_API ? "AmiVoice API：有効（課金あり）" : "AmiVoice API：無効";
$("mode").classList.toggle("on", ALLOW_API);
$("api-note").textContent = ALLOW_API
  ? "JSON がなければ AmiVoice API（ログ保存なし、課金あり）で文字起こしする。"
  : "JSON がないときは文字起こしできない（AmiVoice を呼ぶには --allow-api を付けて起動する）。";
document.querySelectorAll("input[name=src]").forEach(r => r.onchange = () => {
  const v = document.querySelector("input[name=src]:checked").value;
  $("src-sample").hidden = v !== "sample"; $("src-upload").hidden = v !== "upload";
});
fetch("/api/samples").then(r => r.json()).then(list => {
  for (const s of list) { const o = document.createElement("option");
    o.value = JSON.stringify(s); o.textContent = `${s.id}　${s.cond}（${s.engine}）`; $("sample").append(o); }
  if (!list.length) { const o = document.createElement("option"); o.textContent = "サンプルなし（音声を合成すると出ます）";
    o.disabled = true; $("sample").append(o); }
});
const b64 = f => new Promise((ok, ng) => { const r = new FileReader();
  r.onload = () => ok(r.result.split(",")[1]); r.onerror = ng; r.readAsDataURL(f); });
const wavUrl = b => URL.createObjectURL(new Blob([Uint8Array.from(atob(b), c => c.charCodeAt(0))], {type: "audio/wav"}));
async function post(path, body) {
  const r = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const j = await r.json(); if (!r.ok) throw new Error(j.error || r.statusText); return j;
}
function playAt(t) { $("orig").currentTime = Math.max(0, t - 0.5); $("orig").play(); }
function renderText(text) {
  const box = $("text"); box.innerHTML = "";
  text.split(MARK).forEach((part, i) => {
    if (i) { const s = document.createElement("span"); s.className = "redact"; s.textContent = MARK;
      s.title = "マスクした値"; box.append(s); }
    box.append(part);
  });
}
function renderTimeline(res) {
  const tl = $("timeline"); tl.innerHTML = ""; const d = res.stats.audio_s || 1;
  const pct = t => `${Math.min(100, Math.max(0, t / d * 100))}%`;
  for (const [a, b] of res.intervals || []) { const m = document.createElement("div"); m.className = "m";
    m.style.left = pct(a); m.style.width = `calc(${pct(b - a)} + 1px)`; tl.append(m); }
  for (const k of res.checks) { const c = document.createElement("button"); c.className = "c";
    c.style.left = pct(k.t); c.title = `「${k.word}」${k.t.toFixed(1)}秒`; c.setAttribute("aria-label", c.title);
    c.onclick = () => playAt(k.t); tl.append(c); }
  $("dur").textContent = `${d.toFixed(1)}秒`;
}
function renderStats(res) {
  const s = res.stats, dl = $("stats"); dl.innerHTML = "";
  const rows = [["エンジン", s.engine], ["手法", s.method], ["聞き逃した区間のマスク（--guard）", s.guard], ["時刻のずれ", `${s.offset_ms}ms`],
    ["マスクした単語", `${s.masked_tokens} / ${s.tokens}語`], ["マスクした音声", `${s.masked_audio_s} / ${s.audio_s}秒`]];
  for (const [k, v] of rows) { const d = document.createElement("div"); const dt = document.createElement("dt");
    const dd = document.createElement("dd"); dt.textContent = k; dd.textContent = v; d.append(dt, dd); dl.append(d); }
  for (const w of res.warnings) { const d = document.createElement("div"); d.style.gridColumn = "1/-1";
    d.textContent = w; dl.append(d); }
}
$("run").onclick = async () => {
  $("err1").textContent = ""; $("run").disabled = true; $("run").textContent = "マスクしています…";
  try {
    const req = {method: $("method").value, guard: $("guard").value};
    let origUrl = null;
    if (document.querySelector("input[name=src]:checked").value === "sample") {
      if (!$("sample").value || $("sample").selectedOptions[0].disabled) throw new Error("サンプルを選んでください");
      req.sample = JSON.parse($("sample").value);
    } else {
      const w = $("wav").files[0]; if (!w) throw new Error("WAV を選んでください");
      req.wav = await b64(w); origUrl = URL.createObjectURL(w);
      if ($("json").files[0]) req.json = await b64($("json").files[0]);
    }
    const res = await post("/api/mask", req);
    current = res;
    renderText(res.text); renderTimeline(res); renderStats(res);
    $("masked").src = wavUrl(res.masked_wav);
    $("orig").src = origUrl || wavUrl(res.original_wav);
    const c = $("checks"); c.innerHTML = "";
    const box = document.createElement("div");
    if (res.checks.length) {
      box.className = "banner warn";
      const t = document.createElement("div"); const b = document.createElement("b");
      b.textContent = `確認が必要な箇所が ${res.checks.length} か所あります`;
      t.append(b, "キーワードの後に何もマスクしていません。値が聞き取れなかった可能性があります。押すと元の音声をその位置から再生します。");
      const j = document.createElement("div"); j.className = "jump";
      for (const k of res.checks) { const a = document.createElement("button"); a.className = "chip";
        a.textContent = `「${k.word}」${k.t.toFixed(1)}秒`; a.onclick = () => playAt(k.t); j.append(a); }
      t.append(j); box.append(t);
    } else { box.className = "banner ok"; box.textContent = "確認が必要な箇所はありません。"; }
    c.append(box);
    $("confirm-wrap").hidden = !res.checks.length; $("confirm").checked = false;
    $("summary").hidden = true; $("err2").textContent = ""; $("sumnote").textContent = "";
    $("empty").hidden = true; $("result").hidden = false; $("sum").hidden = false; updateSumButton();
  } catch (e) { $("err1").textContent = e.message; }
  finally { $("run").disabled = false; $("run").textContent = "マスクする"; }
};
function updateSumButton() {
  const locked = !current || (current.checks.length > 0 && !$("confirm").checked);
  $("summarize").disabled = locked;
  $("lock").textContent = locked && current ? "確認が必要な箇所を確かめるまで、外部には送れません。" : "";
}
$("confirm").onchange = updateSumButton;
$("summarize").onclick = async () => {
  $("err2").textContent = ""; $("summarize").disabled = true;
  try {
    const r = await post("/api/summarize", {id: current.id, confirmed: $("confirm").checked});
    $("summary").textContent = r.summary; $("summary").hidden = false;
    $("sumnote").textContent = `${r.model} に送ったのはマスク済みの文字起こし ${r.sent_chars} 文字だけ。`;
  } catch (e) { $("err2").textContent = e.message; } finally { updateSumButton(); }
};
</script></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m piiguard.webui", description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--allow-api", action="store_true",
                    help="recognize uploaded WAVs without a saved result with AmiVoice (paid)")
    args = ap.parse_args()
    Handler.allow_api = args.allow_api
    if args.allow_api:
        try:
            load_appkey()
        except SystemExit as e:  # 起動は続ける（認識結果の JSON があれば鍵は要らない）
            print(f"warning: {e.code}; WAVs without a saved result cannot be recognized")
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"PII Guard UI: http://127.0.0.1:{args.port}/  (Ctrl+C to stop; AmiVoice API "
          f"{'enabled' if args.allow_api else 'disabled'})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
