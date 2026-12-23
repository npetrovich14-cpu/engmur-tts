import asyncio
from collections import OrderedDict, deque
import gc
import hashlib
import io
import os
import re
import time
import wave
from typing import Dict, List, Optional, Tuple

import edge_tts
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

try:
    import lameenc
except ImportError:
    lameenc = None

try:
    from piper import PiperVoice
    try:
        from piper.config import SynthesisConfig
    except ImportError:
        SynthesisConfig = None
except ImportError:
    try:
        from piper_tts import PiperVoice
        try:
            from piper_tts import SynthesisConfig
        except ImportError:
            SynthesisConfig = None
    except ImportError:
        PiperVoice = None
        SynthesisConfig = None

PIPER_MODEL_DIR = os.getenv("PIPER_MODEL_DIR", "/app/piper_models")
MAX_TEXT_CHARS = 360
MIN_SPEED = 0.50
MAX_SPEED = 1.30
MAX_AI_PROXY_BYTES = 6 * 1024 * 1024
AI_PROXY_RATE_LIMIT_PER_MIN = max(30, int(os.getenv("AI_PROXY_RATE_LIMIT_PER_MIN", "120")))
GEMINI_MODEL_RE = re.compile(r"^[A-Za-z0-9._-]{2,64}$")
CACHE_MAX_BYTES = max(4, int(os.getenv("TTS_CACHE_MAX_MB", "20"))) * 1024 * 1024
CACHE_MAX_ITEMS = 700
MAX_CONCURRENT = max(1, int(os.getenv("TTS_MAX_CONCURRENT", "4")))
RATE_LIMIT_PER_MIN = max(20, int(os.getenv("TTS_RATE_LIMIT_PER_MIN", "90")))
EDGE_TIMEOUT_SEC = float(os.getenv("EDGE_TIMEOUT_SEC", "6.0"))

# 4 downloadable Piper voices (2 US + 2 UK) for exact 1:1 online preview before phone download,
# plus legacy v6.14 Edge Neural voice IDs kept for backwards compatibility.
VOICES: Dict[str, Dict[str, str]] = {
    "us_lessac": {
        "id": "us_lessac",
        "name": "Lessac",
        "accent": "US",
        "gender": "female",
        "style": "Чистый американский (скачивается ~21 МБ)",
        "primary": "piper",
        "edge": "en-US-AvaNeural",
        "piper": "en_US-lessac-medium",
    },
    "us_ryan": {
        "id": "us_ryan",
        "name": "Ryan",
        "accent": "US",
        "gender": "male",
        "style": "Уверенный мужской US (скачивается ~21 МБ)",
        "primary": "piper",
        "edge": "en-US-AndrewNeural",
        "piper": "en_US-ryan-medium",
    },
    "uk_alba": {
        "id": "uk_alba",
        "name": "Alba",
        "accent": "UK",
        "gender": "female",
        "style": "Мягкий британский (скачивается ~21 МБ)",
        "primary": "piper",
        "edge": "en-GB-SoniaNeural",
        "piper": "en_GB-alba-medium",
    },
    "uk_alan": {
        "id": "uk_alan",
        "name": "Alan",
        "accent": "UK",
        "gender": "male",
        "style": "Классический британский (скачивается ~21 МБ)",
        "primary": "piper",
        "edge": "en-GB-RyanNeural",
        "piper": "en_GB-alan-medium",
    },
    # Legacy v6.14 IDs kept so older installed APKs keep working cleanly
    "us_ava": {
        "id": "us_ava",
        "name": "Ava",
        "accent": "US",
        "gender": "female",
        "style": "Тёплый, живой",
        "primary": "edge",
        "edge": "en-US-AvaNeural",
        "piper": "en_US-lessac-medium",
    },
    "us_andrew": {
        "id": "us_andrew",
        "name": "Andrew",
        "accent": "US",
        "gender": "male",
        "style": "Уверенный, разговорный",
        "primary": "edge",
        "edge": "en-US-AndrewNeural",
        "piper": "en_US-ryan-medium",
    },
    "us_brian": {
        "id": "us_brian",
        "name": "Brian",
        "accent": "US",
        "gender": "male",
        "style": "Спокойный, дикторский",
        "primary": "edge",
        "edge": "en-US-BrianNeural",
        "piper": "en_US-ryan-medium",
    },
    "uk_sonia": {
        "id": "uk_sonia",
        "name": "Sonia",
        "accent": "UK",
        "gender": "female",
        "style": "Чистый британский",
        "primary": "edge",
        "edge": "en-GB-SoniaNeural",
        "piper": "en_GB-alba-medium",
    },
    "uk_ryan": {
        "id": "uk_ryan",
        "name": "Ryan",
        "accent": "UK",
        "gender": "male",
        "style": "Современный британский",
        "primary": "edge",
        "edge": "en-GB-RyanNeural",
        "piper": "en_GB-alan-medium",
    },
    "uk_thomas": {
        "id": "uk_thomas",
        "name": "Thomas",
        "accent": "UK",
        "gender": "male",
        "style": "Мягкий классический",
        "primary": "edge",
        "edge": "en-GB-ThomasNeural",
        "piper": "en_GB-alan-medium",
    },
}

CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WHITESPACE_RE = re.compile(r"\s+")

app = FastAPI(title="Engmur Neural TTS", version="2.0.0", docs_url=None, redoc_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

_synth_semaphore = asyncio.Semaphore(MAX_CONCURRENT)
_piper_lock = asyncio.Lock()
_loaded_piper_name: Optional[str] = None
_loaded_piper_voice = None
_cache: "OrderedDict[str, Tuple[bytes, str, str]]" = OrderedDict()
_cache_bytes: int = 0
_rate_buckets: Dict[str, deque] = {}
_started_at = time.time()
_stats = {"edgeOk": 0, "edgeFail": 0, "piperOk": 0, "cacheHit": 0}


class TtsRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    voice: str = Field(default="us_ava", min_length=3, max_length=32)
    speed: float = Field(default=1.0, ge=MIN_SPEED, le=MAX_SPEED)


def _sanitize_text(raw: str) -> str:
    cleaned = CONTROL_RE.sub(" ", raw)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Text is empty.")
    if len(cleaned) > MAX_TEXT_CHARS:
        cleaned = cleaned[:MAX_TEXT_CHARS].strip()
    return cleaned


def _format_edge_rate(speed: float) -> str:
    pct = int(round((speed - 1.0) * 100))
    pct = max(-50, min(30, pct))
    return f"+{pct}%" if pct >= 0 else f"{pct}%"


def _cache_get(key: str) -> Optional[Tuple[bytes, str, str]]:
    item = _cache.get(key)
    if item is not None:
        _cache.move_to_end(key)
    return item


def _cache_put(key: str, audio: bytes, media_type: str, engine: str) -> None:
    global _cache_bytes
    size = len(audio)
    if size > CACHE_MAX_BYTES // 2:
        return
    old = _cache.pop(key, None)
    if old is not None:
        _cache_bytes -= len(old[0])
    _cache[key] = (audio, media_type, engine)
    _cache_bytes += size
    while len(_cache) > CACHE_MAX_ITEMS or _cache_bytes > CACHE_MAX_BYTES:
        _, evicted = _cache.popitem(last=False)
        _cache_bytes -= len(evicted[0])


def _check_rate_limit(client_ip: str) -> None:
    now = time.monotonic()
    bucket = _rate_buckets.get(client_ip)
    if bucket is None:
        if len(_rate_buckets) > 2000:
            stale = [ip for ip, q in _rate_buckets.items() if not q or (now - q[-1]) > 65.0]
            for ip in stale:
                _rate_buckets.pop(ip, None)
        bucket = deque()
        _rate_buckets[client_ip] = bucket
    cutoff = now - 60.0
    while bucket and bucket[0] < cutoff:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_PER_MIN:
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again shortly.")
    bucket.append(now)


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()[:64]
    return (request.client.host if request.client else "unknown")[:64]


async def _synthesize_edge(text: str, edge_voice: str, speed: float) -> bytes:
    rate_str = _format_edge_rate(speed)
    comm = edge_tts.Communicate(text=text, voice=edge_voice, rate=rate_str)
    chunks: List[bytes] = []

    async def _collect() -> bytes:
        async for chunk in comm.stream():
            if chunk.get("type") == "audio":
                data = chunk.get("data")
                if data:
                    chunks.append(data)
        return b"".join(chunks)

    audio = await asyncio.wait_for(_collect(), timeout=EDGE_TIMEOUT_SEC)
    if len(audio) < 256:
        raise RuntimeError("Empty audio from Edge TTS")
    return audio


def _pcm_wav_to_mp3(wav_bytes: bytes) -> Tuple[bytes, str]:
    if lameenc is None:
        return wav_bytes, "audio/wav"
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        pcm = wf.readframes(wf.getnframes())
    if not pcm:
        raise RuntimeError("Empty PCM from Piper")
    enc = lameenc.Encoder()
    enc.set_bit_rate(48)
    enc.set_in_sample_rate(sample_rate)
    enc.set_channels(channels)
    enc.set_quality(5)
    mp3 = bytes(enc.encode(pcm) + enc.flush())
    if not mp3:
        return wav_bytes, "audio/wav"
    return mp3, "audio/mpeg"


def _synthesize_piper_sync(text: str, piper_name: str, speed: float) -> Tuple[bytes, str]:
    global _loaded_piper_name, _loaded_piper_voice
    if PiperVoice is None:
        raise RuntimeError("piper-tts not available")

    model_path = os.path.join(PIPER_MODEL_DIR, f"{piper_name}.onnx")
    if not os.path.exists(model_path):
        raise RuntimeError(f"Piper model missing: {piper_name}")

    # Keep only 1 Piper model in RAM at a time so 512 MB Render Free never OOMs.
    if _loaded_piper_name != piper_name or _loaded_piper_voice is None:
        _loaded_piper_voice = None
        _loaded_piper_name = None
        gc.collect()
        _loaded_piper_voice = PiperVoice.load(model_path)
        _loaded_piper_name = piper_name

    length_scale = round(1.0 / max(MIN_SPEED, min(MAX_SPEED, speed)), 3)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        if SynthesisConfig is not None:
            try:
                cfg = SynthesisConfig(length_scale=length_scale)
                _loaded_piper_voice.synthesize_wav(text, wf, syn_config=cfg)
            except TypeError:
                _loaded_piper_voice.synthesize(text, wf, length_scale=length_scale)
        elif hasattr(_loaded_piper_voice, "synthesize_wav"):
            try:
                _loaded_piper_voice.synthesize_wav(text, wf, length_scale=length_scale)
            except TypeError:
                _loaded_piper_voice.synthesize_wav(text, wf)
        else:
            _loaded_piper_voice.synthesize(text, wf, length_scale=length_scale)

    return _pcm_wav_to_mp3(buf.getvalue())


@app.get("/health")
async def health() -> Dict[str, object]:
    return {
        "ok": True,
        "engine": "edge-neural+piper-fallback",
        "aiProxy": True,
        "voices": len(VOICES),
        "cacheItems": len(_cache),
        "cacheMb": round(_cache_bytes / (1024 * 1024), 2),
        "uptimeSec": int(time.time() - _started_at),
        "stats": _stats,
    }


_ai_proxy_buckets: Dict[str, deque] = {}


def _check_ai_proxy_rate_limit(client_ip: str) -> None:
    now = time.monotonic()
    bucket = _ai_proxy_buckets.get(client_ip)
    if bucket is None:
        if len(_ai_proxy_buckets) > 2000:
            stale = [ip for ip, q in _ai_proxy_buckets.items() if not q or (now - q[-1]) > 65.0]
            for ip in stale:
                _ai_proxy_buckets.pop(ip, None)
        bucket = deque()
        _ai_proxy_buckets[client_ip] = bucket
    cutoff = now - 60.0
    while bucket and bucket[0] < cutoff:
        bucket.popleft()
    if len(bucket) >= AI_PROXY_RATE_LIMIT_PER_MIN:
        raise HTTPException(status_code=429, detail="AI proxy rate limit exceeded.")
    bucket.append(now)


@app.post("/api/ai-proxy")
async def ai_proxy(request: Request) -> Response:
    """
    Zero-logging HTTPS relay for Groq & Gemini API requests so users in Russia
    can use their keys without VPN. Strict target allowlist (no open proxy).
    """
    if request.headers.get("x-engmur-client", "").strip() != "android-1":
        raise HTTPException(status_code=400, detail="Invalid client")

    _check_ai_proxy_rate_limit(_client_ip(request))

    target = request.headers.get("x-engmur-target", "").strip().lower()
    out_headers: Dict[str, str] = {}
    if target == "groq_chat":
        upstream_url = "https://api.groq.com/openai/v1/chat/completions"
        auth = request.headers.get("authorization", "").strip()
        if not auth:
            raise HTTPException(status_code=401, detail="Missing Authorization header")
        out_headers["Authorization"] = auth
    elif target == "groq_audio":
        upstream_url = "https://api.groq.com/openai/v1/audio/transcriptions"
        auth = request.headers.get("authorization", "").strip()
        if not auth:
            raise HTTPException(status_code=401, detail="Missing Authorization header")
        out_headers["Authorization"] = auth
    elif target == "gemini_generate":
        model = request.headers.get("x-engmur-model", "").strip()
        if not GEMINI_MODEL_RE.match(model):
            raise HTTPException(status_code=400, detail="Invalid model name")
        upstream_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        gkey = request.headers.get("x-goog-api-key", "").strip()
        if not gkey:
            raise HTTPException(status_code=401, detail="Missing API key header")
        out_headers["x-goog-api-key"] = gkey
    else:
        raise HTTPException(status_code=400, detail="Unsupported proxy target")

    ct = request.headers.get("content-type", "").strip()
    if ct:
        out_headers["Content-Type"] = ct

    body = await request.body()
    if not body or len(body) > MAX_AI_PROXY_BYTES:
        raise HTTPException(status_code=413, detail="Invalid payload size")

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(35.0, connect=12.0), follow_redirects=False) as client:
            upstream = await client.post(upstream_url, content=body, headers=out_headers)
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Upstream AI timeout")
    except Exception:
        raise HTTPException(status_code=502, detail="Upstream AI unreachable")

    pass_headers: Dict[str, str] = {"Cache-Control": "no-store", "X-Engmur-Proxy": "render"}
    for h_name in (
        "x-ratelimit-limit-requests",
        "x-ratelimit-remaining-requests",
        "x-ratelimit-limit-tokens",
        "x-ratelimit-remaining-tokens",
        "x-ratelimit-reset-requests",
        "x-ratelimit-reset-tokens",
        "retry-after",
    ):
        val = upstream.headers.get(h_name)
        if val:
            pass_headers[h_name] = val

    media_type = upstream.headers.get("content-type", "application/json")
    return Response(content=upstream.content, status_code=upstream.status_code, media_type=media_type, headers=pass_headers)


@app.get("/voices")
async def list_voices() -> Dict[str, object]:
    public_list = [
        {
            "id": v["id"],
            "name": v["name"],
            "accent": v["accent"],
            "gender": v["gender"],
            "style": v["style"],
        }
        for v in VOICES.values()
    ]
    return {"ok": True, "voices": public_list}


@app.post("/tts")
async def synthesize(payload: TtsRequest, request: Request) -> Response:
    text = _sanitize_text(payload.text)
    voice_id = payload.voice.strip().lower()
    voice_cfg = VOICES.get(voice_id)
    if voice_cfg is None:
        raise HTTPException(status_code=400, detail=f"Unsupported voice: {voice_id}")

    speed = round(max(MIN_SPEED, min(MAX_SPEED, float(payload.speed))), 2)
    cache_key = hashlib.sha256(f"{voice_id}|{speed:.2f}|{text}".encode("utf-8")).hexdigest()

    cached = _cache_get(cache_key)
    if cached is not None:
        _stats["cacheHit"] += 1
        audio, media_type, engine = cached
        return Response(
            content=audio,
            media_type=media_type,
            headers={
                "Cache-Control": "public, max-age=604800",
                "X-TTS-Cache": "HIT",
                "X-TTS-Engine": engine,
            },
        )

    _check_rate_limit(_client_ip(request))

    async with _synth_semaphore:
        cached = _cache_get(cache_key)
        if cached is not None:
            _stats["cacheHit"] += 1
            audio, media_type, engine = cached
        else:
            audio = b""
            media_type = "audio/mpeg"
            engine = "edge"
            if voice_cfg.get("primary") == "piper":
                async with _piper_lock:
                    loop = asyncio.get_running_loop()
                    try:
                        audio, media_type = await loop.run_in_executor(
                            None,
                            _synthesize_piper_sync,
                            text,
                            voice_cfg["piper"],
                            speed,
                        )
                        engine = "piper"
                        _stats["piperOk"] += 1
                    except Exception:
                        audio = await _synthesize_edge(text, voice_cfg["edge"], speed)
                        engine = "edge"
                        _stats["edgeOk"] += 1
            else:
                try:
                    audio = await _synthesize_edge(text, voice_cfg["edge"], speed)
                    _stats["edgeOk"] += 1
                except Exception:
                    _stats["edgeFail"] += 1
                    async with _piper_lock:
                        loop = asyncio.get_running_loop()
                        try:
                            audio, media_type = await loop.run_in_executor(
                                None,
                                _synthesize_piper_sync,
                                text,
                                voice_cfg["piper"],
                                speed,
                            )
                            engine = "piper"
                            _stats["piperOk"] += 1
                        except Exception as exc:
                            raise HTTPException(status_code=503, detail=f"TTS unavailable: {exc}") from exc
            _cache_put(cache_key, audio, media_type, engine)

    return Response(
        content=audio,
        media_type=media_type,
        headers={
            "Cache-Control": "public, max-age=604800",
            "X-TTS-Cache": "MISS",
            "X-TTS-Engine": engine,
        },
    )


@app.get("/", response_class=HTMLResponse)
async def preview_page() -> str:
    return """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Engmur Neural TTS</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background: #0d1117; color: #e6edf3; margin: 0; padding: 24px; }
  .wrap { max-width: 600px; margin: 0 auto; background: #161b22; border: 1px solid #30363d; border-radius: 16px; padding: 20px; }
  h1 { margin: 0 0 6px; font-size: 20px; }
  p { margin: 0 0 14px; color: #8b949e; font-size: 14px; }
  label { display: block; font-size: 13px; color: #8b949e; margin: 12px 0 6px; }
  textarea, select, input { width: 100%; box-sizing: border-box; background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 10px; padding: 10px 12px; font-size: 15px; }
  button { margin-top: 14px; width: 100%; background: #58a6ff; color: #0d1117; border: 0; border-radius: 10px; padding: 12px; font-size: 15px; font-weight: 700; cursor: pointer; }
  button:disabled { opacity: .6; cursor: wait; }
  audio { width: 100%; margin-top: 14px; }
  #status { margin-top: 10px; font-size: 13px; color: #8b949e; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Engmur Neural TTS</h1>
  <p>Живые нейро-голоса (Edge Neural + резервный Piper ONNX) для приложения Engmur.</p>
  <label for="voice">Голос</label>
  <select id="voice"></select>
  <label for="speed">Скорость: <span id="speedVal">1.00</span>x</label>
  <input id="speed" type="range" min="0.7" max="1.3" step="0.05" value="1.0" />
  <label for="text">Текст на английском</label>
  <textarea id="text" rows="3">Good evening! Let's practice your English pronunciation together so every sentence sounds clear and natural.</textarea>
  <button id="playBtn">Озвучить</button>
  <audio id="player" controls></audio>
  <div id="status"></div>
</div>
<script>
const voiceSel = document.getElementById('voice');
const speedEl = document.getElementById('speed');
const speedVal = document.getElementById('speedVal');
const textEl = document.getElementById('text');
const playBtn = document.getElementById('playBtn');
const player = document.getElementById('player');
const statusEl = document.getElementById('status');
let lastUrl = null;
speedEl.oninput = () => speedVal.textContent = Number(speedEl.value).toFixed(2);
fetch('/voices').then(r => r.json()).then(d => {
  (d.voices || []).forEach(v => {
    const opt = document.createElement('option');
    opt.value = v.id;
    opt.textContent = `${v.name} (${v.accent}, ${v.gender === 'female' ? 'жен.' : 'муж.'}) — ${v.style}`;
    voiceSel.appendChild(opt);
  });
});
playBtn.onclick = async () => {
  playBtn.disabled = true;
  statusEl.textContent = 'Синтез...';
  const t0 = performance.now();
  try {
    const resp = await fetch('/tts', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: textEl.value, voice: voiceSel.value, speed: Number(speedEl.value)})
    });
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    const blob = await resp.blob();
    if (lastUrl) URL.revokeObjectURL(lastUrl);
    lastUrl = URL.createObjectURL(blob);
    player.src = lastUrl;
    await player.play();
    const ms = Math.round(performance.now() - t0);
    statusEl.textContent = `Готово за ${ms} мс • ${(blob.size / 1024).toFixed(1)} КБ • движок: ${resp.headers.get('X-TTS-Engine') || '-'} • кэш: ${resp.headers.get('X-TTS-Cache') || '-'}`;
  } catch (e) {
    statusEl.textContent = 'Ошибка: ' + e.message;
  } finally {
    playBtn.disabled = false;
  }
};
</script>
</body>
</html>
"""
