"""Is this text real? Cheap checks used by routing, the page gate and the region gate."""
import re
import string
from functools import cache
from pathlib import Path

from core.config import MAX_GARBAGE, MAX_NONWORD, MAX_SYMBOLS, NONWORD_MIN_CHARS

BULLET = re.compile(r"^\s*([•▪◦\-–*]|\(?\d{1,2}[.)]|\(?[a-z][.)])\s+")
SYMBOLS = set("#<>=+@*/;{}[]\\^~|&!")
PUNCT = string.punctuation + "“”‘’—–•■▪"
SUFFIXES = [("s", ""), ("es", ""), ("ies", "y"), ("ed", ""), ("ed", "e"), ("ing", ""), ("ing", "e"), ("ly", ""), ("'s", "")]


def garbage_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    bad = sum(c == "�" or not c.isprintable() or "" <= c <= "" for c in chars)
    return bad / len(chars)


def undecodable(text: str, kind: str = "paragraph") -> bool:
    """Text from a font whose encoding is broken: unprintable glyphs ("\ufffd"), or printable-but-shifted
    characters ("=<6>?J+B:F>*:</+>"). Code and formulas are symbol-heavy by nature, so only the first check applies."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return False
    if garbage_ratio(text) > MAX_GARBAGE:
        return True
    return kind not in ("code", "formula") and sum(c in SYMBOLS for c in chars) / len(chars) > MAX_SYMBOLS


def nonword_ratio(text: str) -> float:
    """Share of tokens that aren't words or numbers. Catches 'plausible garbage': printable but meaningless,
    e.g. a bad OCR layer over handwriting ("!4;-1i^4/ 4lA /t"). Real text on this corpus: <=0.32, junk: >=0.64."""
    toks = [t.strip(PUNCT) for t in text.split()]
    toks = [t for t in toks if t]
    if not toks:
        return 0.0
    ok = sum(t.isalpha() or t.replace(",", "").replace(".", "").isdigit() for t in toks)
    return 1 - ok / len(toks)


def is_junk(p: dict) -> bool:
    return p["garbage"] > MAX_GARBAGE or (p["chars"] >= NONWORD_MIN_CHARS and p["nonword"] > MAX_NONWORD)


@cache
def english_words() -> frozenset:
    p = Path("/usr/share/dict/words")
    return frozenset(w.strip().lower() for w in p.open()) if p.exists() else frozenset()


def word_rate(text: str) -> float:
    """Share of alphabetic words (2+ letters) found in an English word list. Catches OCR'd handwriting,
    which is made of real-looking letters ("Fair deig, bat high wme") that nonword_ratio lets through."""
    # ponytail: English-only list; non-English pages look like failures (-> VLM, costs a call). Per-language lists when needed
    words = english_words()
    # Capitalised = names, not in any list. Non-Latin words count as unknown: OCR guessing Cyrillic on English ink
    found = [w for w in re.findall(r"[^\W\d_]{2,}", text) if not w[0].isupper()]
    if not words or not found:  # no word list on this machine (Linux: install wamerican) -> gate disabled
        return 1.0

    def known(w):  # the macOS list has no inflections: "workers", "refuses", "spies"
        if not w.isascii():
            return False
        w = w.lower()
        stems = [w] + [w[:-len(s)] + r for s, r in SUFFIXES if w.endswith(s)]
        return any(s in words for s in stems)
    return sum(map(known, found)) / len(found)


def is_listy(text: str) -> bool:
    """Bullet text is never a heading, even when it's short and big (slide bullets)."""
    return bool(BULLET.match(text)) or "•" in text
