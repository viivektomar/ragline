"""Gemini via LangChain: image -> text, rate limited, retried, cached on disk."""
import base64
import hashlib
import io
import json
import logging
import os
import time
from functools import lru_cache
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI
from PIL import Image

from .prompts import PROMPT, PROMPT_VERSION

log = logging.getLogger(__name__)

MODEL = os.environ.get("VLM_MODEL", "gemini-3.5-flash-lite")
RPM = int(os.environ.get("VLM_RPM", "15"))  # requests/minute; free-tier quota for flash-lite is 15 (30 got 4/48 429s)
MAX_SIDE = 2048  # larger images get resized by the API anyway; sending them only slows the upload
# one limiter shared by every thread, so we stay under RPM instead of hitting 429s and backing off
LIMITER = InMemoryRateLimiter(requests_per_second=RPM / 60, max_bucket_size=1)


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


@lru_cache
def llm(key: str) -> ChatGoogleGenerativeAI:
    # max_retries: rate limited / server busy / dropped connection are retried with backoff by the client
    return ChatGoogleGenerativeAI(model=MODEL, google_api_key=key, temperature=0, max_retries=5, timeout=120,
                                  rate_limiter=LIMITER)


def transcribe(jpeg: bytes, key: str, prompt: str = PROMPT) -> dict:
    msg = HumanMessage(content=[
        {"type": "image_url", "image_url": f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode()}"},
        {"type": "text", "text": prompt},
    ])
    t = time.perf_counter()
    res = llm(key).invoke([msg])
    usage = dict(res.usage_metadata or {})  # input_tokens / output_tokens / total_tokens
    finish = res.response_metadata.get("finish_reason")  # no text: blank image, or blocked (this says which)
    log.debug("%s %.1fs finish=%s in=%s out=%s", MODEL, time.perf_counter() - t, finish,
              usage.get("input_tokens"), usage.get("output_tokens"))
    return {"text": res.text.strip(), "finish": finish, "usage": usage}


def cached_transcribe(png: Path, key: str, cache_dir: Path, prompt: str = PROMPT) -> dict:
    jpeg = to_vlm_jpeg(png)
    tag = f"|{MODEL}|{PROMPT_VERSION}" + ("" if prompt == PROMPT else "|" + hashlib.sha256(prompt.encode()).hexdigest()[:12])
    f = cache_dir / (hashlib.sha256(jpeg + tag.encode()).hexdigest() + ".json")
    if f.exists():  # also dedupes: the same logo on 40 pages is described once
        log.debug("cache hit %s", png.name)
        return {**json.loads(f.read_text()), "cached": True}
    got = transcribe(jpeg, key, prompt)
    f.write_text(json.dumps(got))
    return got
