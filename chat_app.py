"""Local web chat for comparing the NOVA and Transformer checkpoints."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import torch
from tokenizers import Tokenizer

from nova.config import (
    ATTN_EVERY,
    ATTN_HEADS,
    CKPT_PATH,
    DEFAULT_SYS,
    D_MODEL,
    PROJECT_ROOT,
    SEQ_LEN,
    SFT_CKPT_PATH,
    TOK_PATH,
)
from nova.inference import generate_reply
from nova.layers import FastCausalAttention, NovaLM, cuda_autocast


ROOT = Path(PROJECT_ROOT)
TOKENIZER_PATH = Path(TOK_PATH)
MODEL_SPECS = {
    "nova": {
        "label": "NOVA-LM Hybrid",
        "attn_every": ATTN_EVERY,
        "checkpoints": ("compare_nova_sft.pt", Path(SFT_CKPT_PATH).name, Path(CKPT_PATH).name),
    },
    "transformer": {
        "label": "Baseline Transformer",
        "attn_every": 1,
        "checkpoints": ("compare_baseline_sft.pt", "baseline_sft.pt"),
    },
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
else:
    AMP_DTYPE = torch.float32


def _checkpoint_for(model_id: str) -> Path | None:
    for name in MODEL_SPECS[model_id]["checkpoints"]:
        path = ROOT / name
        if path.is_file():
            return path
    return None


def model_catalog() -> list[dict[str, Any]]:
    catalog = []
    for model_id, spec in MODEL_SPECS.items():
        checkpoint = _checkpoint_for(model_id)
        available = checkpoint is not None and TOKENIZER_PATH.is_file()
        catalog.append({
            "id": model_id,
            "label": spec["label"],
            "available": available,
            "checkpoint": checkpoint.name if checkpoint else None,
            "reason": None if available else f"체크포인트 또는 {TOKENIZER_PATH.name} 파일을 찾을 수 없습니다.",
        })
    return catalog


class ChatRuntime:
    """Loads one model at a time and keeps active conversation caches on device."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.tokenizer: Tokenizer | None = None
        self.active_id: str | None = None
        self.model: NovaLM | None = None
        self.states: dict[str, dict[str, Any]] = {}
        self.metrics: dict[str, dict[str, dict[str, float]]] = {}

    def _load(self, model_id: str) -> None:
        if model_id not in MODEL_SPECS:
            raise ValueError("알 수 없는 모델입니다.")
        if self.model is not None and self.active_id == model_id:
            return

        checkpoint = _checkpoint_for(model_id)
        if checkpoint is None:
            raise FileNotFoundError(f"{MODEL_SPECS[model_id]['label']} 체크포인트를 찾지 못했습니다.")
        if not TOKENIZER_PATH.is_file():
            raise FileNotFoundError(f"토크나이저 파일을 찾지 못했습니다: {TOKENIZER_PATH.name}")

        self.model = None
        self.active_id = None
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        model = NovaLM(attn_every=MODEL_SPECS[model_id]["attn_every"]).to(DEVICE)
        saved = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
        weights = saved.get("state_dict", saved) if isinstance(saved, dict) else saved
        model.load_state_dict(weights)
        model.eval()

        if self.tokenizer is None:
            self.tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
        self.model = model
        self.active_id = model_id

    def _initial_state(self) -> Any:
        assert self.model is not None and self.tokenizer is not None
        ids = [self.tokenizer.token_to_id("<|system|>")]
        ids.extend(self.tokenizer.encode(DEFAULT_SYS).ids)
        ids.append(self.tokenizer.token_to_id("<|end|>"))
        if any(token_id is None for token_id in ids):
            raise RuntimeError("토크나이저에 대화용 특수 토큰이 없습니다.")

        layer_states = []
        cache_dtype = AMP_DTYPE if DEVICE.type == "cuda" else torch.float32
        for block in self.model.blocks:
            if isinstance(block.mixer, FastCausalAttention):
                layer_states.append((
                    torch.zeros(1, ATTN_HEADS, 2 * SEQ_LEN, D_MODEL // ATTN_HEADS, device=DEVICE, dtype=cache_dtype),
                    torch.zeros(1, ATTN_HEADS, 2 * SEQ_LEN, D_MODEL // ATTN_HEADS, device=DEVICE, dtype=cache_dtype),
                    0,
                    0,
                ))
            else:
                layer_states.append(None)

        with torch.inference_mode(), cuda_autocast(DEVICE.type == "cuda", AMP_DTYPE):
            _, state = self.model(
                torch.tensor([ids], dtype=torch.long, device=DEVICE),
                state=(layer_states, 0),
            )
        return state

    def reply(self, payload: dict[str, Any]) -> dict[str, Any]:
        model_id = str(payload.get("model", "nova"))
        session_id = str(payload.get("session_id", ""))[:100]
        user_text = str(payload.get("message", "")).strip()
        if not session_id:
            raise ValueError("채팅 세션이 없습니다. 새 채팅을 눌러 주세요.")
        if not user_text:
            raise ValueError("메시지를 입력해 주세요.")
        if len(user_text) > 12000:
            raise ValueError("메시지는 12,000자 이하로 입력해 주세요.")

        temperature = float(payload.get("temperature", 0.6))
        max_new_tokens = int(payload.get("max_new_tokens", 160))
        if not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise ValueError("온도는 0에서 2 사이여야 합니다.")
        if not 16 <= max_new_tokens <= SEQ_LEN:
            raise ValueError(f"최대 생성 토큰은 16에서 {SEQ_LEN} 사이여야 합니다.")

        with self.lock, torch.inference_mode():
            self._load(model_id)
            assert self.model is not None and self.tokenizer is not None
            model_states = self.states.setdefault(session_id, {})
            state = model_states.get(model_id)
            if state is None:
                state = self._initial_state()

            if DEVICE.type == "cuda":
                torch.cuda.synchronize(DEVICE)
                vram_before = torch.cuda.memory_allocated(DEVICE)
                torch.cuda.reset_peak_memory_stats(DEVICE)
            else:
                vram_before = 0

            started = time.perf_counter()
            answer, state, output_tokens = generate_reply(
                self.model,
                self.tokenizer,
                state,
                user_text,
                DEVICE,
                AMP_DTYPE,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                stream_print=False,
                prompt_mode="sft",
                return_token_count=True,
            )
            if DEVICE.type == "cuda":
                torch.cuda.synchronize(DEVICE)
            elapsed = max(0.0, time.perf_counter() - started)
            vram_peak = torch.cuda.max_memory_allocated(DEVICE) if DEVICE.type == "cuda" else 0
            vram_extra = max(0, vram_peak - vram_before) if DEVICE.type == "cuda" else 0

            model_states[model_id] = state
            session_metrics = self.metrics.setdefault(session_id, {})
            aggregate = session_metrics.setdefault(model_id, {
                "requests": 0, "seconds": 0.0, "tokens": 0,
                "peak_vram_sum": 0.0, "peak_vram_max": 0.0,
            })
            aggregate["requests"] += 1
            aggregate["seconds"] += elapsed
            aggregate["tokens"] += output_tokens
            if DEVICE.type == "cuda":
                aggregate["peak_vram_sum"] += vram_peak
                aggregate["peak_vram_max"] = max(aggregate["peak_vram_max"], vram_peak)

            response_stats = {
                "model": MODEL_SPECS[model_id]["label"],
                "seconds": elapsed,
                "tokens": output_tokens,
                "tokens_per_second": output_tokens / elapsed if elapsed else 0.0,
                "vram_before_mb": vram_before / (1024 ** 2) if DEVICE.type == "cuda" else None,
                "vram_peak_mb": vram_peak / (1024 ** 2) if DEVICE.type == "cuda" else None,
                "vram_extra_mb": vram_extra / (1024 ** 2) if DEVICE.type == "cuda" else None,
            }
            overall = []
            for used_model_id, values in session_metrics.items():
                count = int(values["requests"])
                overall.append({
                    "model": MODEL_SPECS[used_model_id]["label"],
                    "requests": count,
                    "tokens": int(values["tokens"]),
                    "avg_seconds": values["seconds"] / count,
                    "avg_tokens_per_second": values["tokens"] / values["seconds"] if values["seconds"] else 0.0,
                    "avg_peak_vram_mb": values["peak_vram_sum"] / count / (1024 ** 2) if DEVICE.type == "cuda" else None,
                    "max_peak_vram_mb": values["peak_vram_max"] / (1024 ** 2) if DEVICE.type == "cuda" else None,
                })

            return {
                "answer": answer,
                "response_stats": response_stats,
                "overall_stats": overall,
                "device": str(DEVICE),
                "checkpoint": _checkpoint_for(model_id).name,
            }

    def reset(self, session_id: str) -> None:
        with self.lock:
            self.states.pop(session_id, None)
            self.metrics.pop(session_id, None)


RUNTIME = ChatRuntime()


PAGE = r'''<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NOVA Lab Chat</title>
<style>
:root{color-scheme:dark;--bg:#0b0d12;--panel:#121620;--line:#252b38;--muted:#98a2b3;--text:#edf1f7;--accent:#8b7cff;--green:#64d6a2;--blue:#79b8ff}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(1000px 500px at 85% -20%,#29234e 0%,transparent 65%),var(--bg);color:var(--text);font:15px/1.5 Inter,"Segoe UI",sans-serif;height:100vh;display:flex;justify-content:center}
.app{width:min(1200px,100%);height:100vh;display:grid;grid-template-rows:auto 1fr auto;padding:18px 22px;gap:14px}.top{display:flex;align-items:center;gap:14px;border:1px solid var(--line);background:#11151eee;border-radius:18px;padding:12px 16px}.brand{font-weight:750;letter-spacing:.2px;font-size:17px;margin-right:auto}.brand small{display:block;color:var(--muted);font-weight:450;font-size:12px}.controls{display:flex;gap:9px;align-items:center}select,button,input,textarea{font:inherit;color:var(--text)}select,.smallbtn,.send,.settings input{background:#1a2030;border:1px solid #30384a;border-radius:10px;padding:9px 12px}select{min-width:230px}.smallbtn{cursor:pointer}.smallbtn:hover,.send:hover{border-color:var(--accent)}.body{min-height:0;display:grid;grid-template-columns:minmax(0,1fr) 315px;gap:14px}.chat,.side{min-height:0;border:1px solid var(--line);background:#11151eea;border-radius:18px}.chat{display:grid;grid-template-rows:1fr auto;overflow:hidden}.messages{overflow:auto;padding:22px clamp(14px,4vw,54px);display:flex;flex-direction:column;gap:18px}.empty{margin:auto;text-align:center;color:var(--muted);max-width:440px}.empty h1{color:var(--text);font-size:27px;margin:0 0 8px}.msg{max-width:min(820px,95%);white-space:pre-wrap;overflow-wrap:anywhere;padding:13px 16px;border-radius:15px}.msg.user{align-self:flex-end;background:#29244b;border:1px solid #49417d}.msg.assistant{align-self:flex-start;background:#171c27;border:1px solid #2c3443}.who{font-size:11px;color:var(--muted);margin-bottom:5px}.answertext{white-space:pre-wrap}.statsbox{margin-top:12px;padding-top:10px;border-top:1px solid #30384a;max-width:100%;overflow:auto}.statsbox h4{margin:0 0 6px;color:#c7c0ff;font-size:12px}.composer{border-top:1px solid var(--line);padding:12px;display:flex;gap:10px;align-items:flex-end}.composer textarea{resize:vertical;min-height:48px;max-height:160px;flex:1;background:#171c27;border:1px solid #30384a;border-radius:12px;padding:12px;outline:none}.composer textarea:focus{border-color:var(--accent)}.send{cursor:pointer;background:#6556d9;border-color:#7669ec;padding:11px 17px;font-weight:650}.send:disabled{opacity:.55;cursor:wait}.side{padding:17px;overflow:auto}.side h2{font-size:14px;margin:0 0 12px}.hint{font-size:12px;color:var(--muted);margin:-6px 0 14px}.settings{display:grid;grid-template-columns:1fr 1fr;gap:9px}.settings label{display:grid;gap:5px;color:var(--muted);font-size:12px}.settings input{width:100%;padding:8px}.device{font-size:12px;color:var(--muted);margin:12px 0 18px}.notice{font-size:12px;color:#c7c0ff;border:1px solid #393456;background:#1b1930;padding:10px;border-radius:10px;margin-bottom:15px}.tablewrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:11px;white-space:nowrap}th,td{padding:7px 6px;border-bottom:1px solid #2a3040;text-align:right}th{color:var(--muted);font-weight:550}th:first-child,td:first-child{text-align:left}.no-data{color:var(--muted);font-size:12px;padding:10px 0}.status{font-size:12px;color:var(--muted);min-height:18px;padding:0 6px}.foot{font-size:11px;color:#778194;text-align:center}@media(max-width:850px){.app{padding:10px;gap:9px}.body{grid-template-columns:1fr;grid-template-rows:minmax(300px,1fr) auto}.side{max-height:260px}.top{flex-wrap:wrap}.brand{width:100%}.controls{width:100%}select{flex:1;min-width:0}}
</style></head><body><main class="app">
<header class="top"><div class="brand">NOVA Lab Chat<small>로컬 모델 비교 · 답변별 성능 측정</small></div><div class="controls"><select id="model"></select><button class="smallbtn" id="newchat">＋ 새 채팅</button></div></header>
<section class="body"><section class="chat"><div class="messages" id="messages"><div class="empty"><h1>무엇을 물어볼까요?</h1><div>모델을 선택하고 질문해 보세요. 답변마다 생성 시간, 토큰 속도, VRAM을 표시합니다.</div></div></div><form class="composer" id="form"><textarea id="prompt" placeholder="메시지를 입력하세요 · Enter 전송, Shift+Enter 줄바꿈" required></textarea><button class="send" id="send">보내기</button></form></section>
<aside class="side"><h2>생성 설정</h2><p class="hint">모델별 대화 문맥은 독립적으로 유지됩니다.</p><div class="settings"><label>온도<input id="temperature" type="number" min="0" max="2" step="0.1" value="0.6"></label><label>최대 토큰<input id="max_tokens" type="number" min="16" max="1024" step="16" value="160"></label></div><div class="device" id="device">장치 확인 중…</div><div class="notice">새 채팅을 누르면 대화와 누적 성능 기록이 모두 초기화됩니다. GPU VRAM 수치는 모델 가중치를 포함한 peak와 생성 중 추가 사용량을 함께 보여줍니다.</div><h2>이 채팅의 전체 성능</h2><div class="tablewrap" id="overall"><div class="no-data">아직 생성 기록이 없습니다.</div></div><div class="status" id="status"></div></aside></section><div class="foot">모델 파일과 입력은 이 컴퓨터에서 처리됩니다.</div>
</main><script>
const $=id=>document.getElementById(id);let sessionId=crypto.randomUUID?crypto.randomUUID():String(Date.now())+Math.random();let busy=false;
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function addUser(text){const box=document.createElement('article');box.className='msg user';box.textContent=text;const wrap=document.createElement('div');wrap.className='who';wrap.textContent='나';box.prepend(wrap);$('messages').append(box);scrollBottom()}
function addAssistant(text,stats,overallStats){const box=document.createElement('article');box.className='msg assistant';const who=document.createElement('div');who.className='who';who.textContent=stats.model;const body=document.createElement('div');body.className='answertext';body.textContent=text;box.append(who,body);const detail=document.createElement('div');detail.className='statsbox';detail.innerHTML=`<h4>이번 답변 성능</h4><div class="tablewrap"><table><thead><tr><th>모델</th><th>생성 시간</th><th>토큰</th><th>토큰/s</th><th>VRAM 전</th><th>VRAM peak</th><th>추가 사용</th></tr></thead><tbody><tr><td>${esc(stats.model)}</td><td>${stats.seconds.toFixed(2)}초</td><td>${stats.tokens}</td><td>${stats.tokens_per_second.toFixed(2)}</td><td>${fmt(stats.vram_before_mb)}</td><td>${fmt(stats.vram_peak_mb)}</td><td>${fmt(stats.vram_extra_mb)}</td></tr></tbody></table></div><h4 style="margin-top:10px">채팅 전체 누적</h4><div class="tablewrap">${overallTable(overallStats)}</div>`;box.append(detail);$('messages').append(box);scrollBottom()}
function fmt(v){return v==null?'N/A':`${v.toFixed(0)} MB`}
function overallTable(rows){if(!rows||!rows.length)return '<div class="no-data">아직 생성 기록이 없습니다.</div>';return `<table><thead><tr><th>모델</th><th>답변</th><th>토큰</th><th>평균 초</th><th>평균 토큰/s</th><th>평균 VRAM</th><th>최대 VRAM</th></tr></thead><tbody>${rows.map(r=>`<tr><td>${esc(r.model)}</td><td>${r.requests}</td><td>${r.tokens}</td><td>${r.avg_seconds.toFixed(2)}</td><td>${r.avg_tokens_per_second.toFixed(2)}</td><td>${fmt(r.avg_peak_vram_mb)}</td><td>${fmt(r.max_peak_vram_mb)}</td></tr>`).join('')}</tbody></table>`}
function scrollBottom(){$('messages').scrollTop=$('messages').scrollHeight}
async function init(){try{const r=await fetch('/api/models'),d=await r.json();$('device').textContent=`장치: ${d.device} · 정밀도: ${d.precision}`;const select=$('model');select.innerHTML='';for(const m of d.models){const o=document.createElement('option');o.value=m.id;o.textContent=m.available?`${m.label} · ${m.checkpoint}`:`${m.label} · 체크포인트 없음`;o.disabled=!m.available;select.append(o)}if(!d.models.some(m=>m.available))$('status').textContent='체크포인트와 nova_500m_bpe.json을 프로젝트 폴더에 넣어 주세요.'}catch(e){$('status').textContent='서버에 연결할 수 없습니다.'}}
$('form').addEventListener('submit',async e=>{e.preventDefault();if(busy)return;const text=$('prompt').value.trim();if(!text)return;busy=true;$('send').disabled=true;$('status').textContent='답변 생성 중…';addUser(text);$('prompt').value='';try{const res=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({session_id:sessionId,model:$('model').value,message:text,temperature:Number($('temperature').value),max_new_tokens:Number($('max_tokens').value)})});const data=await res.json();if(!res.ok)throw new Error(data.error||'답변 생성에 실패했습니다.');addAssistant(data.answer,data.response_stats,data.overall_stats);$('overall').innerHTML=overallTable(data.overall_stats);$('status').textContent=`완료 · ${data.checkpoint} · ${data.device}`}catch(err){const box=document.createElement('div');box.className='msg assistant';box.textContent=`오류: ${err.message}`;$('messages').append(box);$('status').textContent='오류가 발생했습니다.'}finally{busy=false;$('send').disabled=false;$('prompt').focus()}});
$('prompt').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();$('form').requestSubmit()}});
$('newchat').addEventListener('click',async()=>{if(busy)return;await fetch('/api/reset',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({session_id:sessionId})}).catch(()=>{});sessionId=crypto.randomUUID?crypto.randomUUID():String(Date.now())+Math.random();$('messages').innerHTML='<div class="empty"><h1>새 채팅</h1><div>모델을 선택하고 질문해 보세요. 답변마다 성능 표가 기록됩니다.</div></div>';$('overall').innerHTML='<div class="no-data">아직 생성 기록이 없습니다.</div>';$('status').textContent='대화와 성능 기록을 초기화했습니다.';$('prompt').focus()});init();
</script></body></html>'''


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "NOVALabChat/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        print("[chat] " + fmt % args)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 1_000_000:
            raise ValueError("요청 본문이 비어 있거나 너무 큽니다.")
        value = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("잘못된 요청입니다.")
        return value

    def do_GET(self) -> None:
        route = urlparse(self.path).path
        if route == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif route == "/api/models":
            self._send_json(200, {
                "models": model_catalog(),
                "device": str(DEVICE),
                "precision": str(AMP_DTYPE).replace("torch.", ""),
            })
        else:
            self._send_json(404, {"error": "찾을 수 없는 경로입니다."})

    def do_POST(self) -> None:
        route = urlparse(self.path).path
        try:
            payload = self._read_json()
            if route == "/api/chat":
                self._send_json(200, RUNTIME.reply(payload))
            elif route == "/api/reset":
                session_id = str(payload.get("session_id", ""))[:100]
                RUNTIME.reset(session_id)
                self._send_json(200, {"ok": True})
            else:
                self._send_json(404, {"error": "찾을 수 없는 경로입니다."})
        except (ValueError, FileNotFoundError) as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"error": f"모델 응답 중 오류가 발생했습니다: {exc}"})


def main() -> None:
    parser = argparse.ArgumentParser(description="NOVA-LM / Transformer local web chat")
    parser.add_argument("--host", default="127.0.0.1", help="기본값은 로컬 전용 127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), RequestHandler)
    print(f"NOVA Lab Chat: http://{args.host}:{args.port}")
    print(f"모델 장치: {DEVICE} ({AMP_DTYPE}) | 프로젝트: {ROOT}")
    print("종료하려면 Ctrl+C를 누르세요.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n채팅 서버를 종료합니다.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
