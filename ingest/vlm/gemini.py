"""Gemini REST client: image -> text, rate limited, retried, cached on disk."""
import base64
import hashlib
import io
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

from .prompts import PROMPT, PROMPT_VERSION

MODEL = os.environ.get("VLM_MODEL", "gemini-3.5-flash-lite")
RPM = int(os.environ.get("VLM_RPM", "30"))  # requests/minute we allow ourselves; keep below the key's quota
MAX_SIDE = 2048  # larger images get resized by the API anyway; sending them only slows the upload
URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
RETRY_CODES = (429, 500, 503)  # rate limited / server busy: wait and retry; anything else is a real error


def to_vlm_jpeg(path: Path) -> bytes:
    """Lossless crop on disk -> small JPEG for the upload. The PNG stays as the source of truth."""
    raw = path.read_bytes()
    if raw[:3] == b"\xff\xd8\xff" and len(raw) < 1_000_000:
        return raw  # already a JPEG: re-encoding only loses quality a second time
    img = Image.open(io.BytesIO(raw))  # multi-page TIFF: first frame only; split pages before this
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, "white")  # transparent -> white; plain convert() turns it black
        bg.paste(img, mask=img.getchannel("A"))
        img = bg
    else:
        img = img.convert("RGB")  # CMYK, grayscale, palette
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()


_slot_lock, _next_slot = threading.Lock(), [0.0]


def wait_turn():
    """Space requests 60/RPM seconds apart across all threads, so we don't hit the rate limit in the first place."""
    with _slot_lock:
        now = time.monotonic()
        start = max(now, _next_slot[0])
        _next_slot[0] = start + 60 / RPM
    time.sleep(max(0.0, start - now))


def transcribe(jpeg: bytes, key: str, prompt: str = PROMPT) -> dict:
    body = json.dumps({
        "contents": [{"parts": [{"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(jpeg).decode()}},
                                {"text": prompt}]}],
        "generationConfig": {"temperature": 0},
    }).encode()
    for attempt in range(5):
        wait_turn()
        req = urllib.request.Request(URL.format(MODEL), body, {"x-goog-api-key": key, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                res = json.load(r)
            cand = (res.get("candidates") or [{}])[0]
            parts = cand.get("content", {}).get("parts") or []  # no parts: blank image, or blocked (finishReason says which)
            return {"text": "".join(p.get("text", "") for p in parts).strip(), "finish": cand.get("finishReason"),
                    "usage": res.get("usageMetadata", {})}
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_CODES:
                raise
            delay = float(e.headers.get("Retry-After") or 5 * 2**attempt)
        except (TimeoutError, ConnectionError, urllib.error.URLError):  # ConnectionError: reset / remote disconnected
            delay = 5 * 2**attempt
        time.sleep(delay)
    raise RuntimeError(f"{MODEL}: no answer after 5 attempts")


def cached_transcribe(png: Path, key: str, cache_dir: Path, prompt: str = PROMPT) -> dict:
    jpeg = to_vlm_jpeg(png)
    tag = f"|{MODEL}|{PROMPT_VERSION}" + ("" if prompt == PROMPT else "|" + hashlib.sha256(prompt.encode()).hexdigest()[:12])
    f = cache_dir / (hashlib.sha256(jpeg + tag.encode()).hexdigest() + ".json")
    if f.exists():  # also dedupes: the same logo on 40 pages is described once
        return {**json.loads(f.read_text()), "cached": True}
    got = transcribe(jpeg, key, prompt)
    f.write_text(json.dumps(got))
    return got
