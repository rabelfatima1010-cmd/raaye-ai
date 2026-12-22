"""Text normalization for Urdu script, Roman Urdu and code-mixed text.

Roman Urdu has no standard spelling: the same word is written "nahi", "nhi",
"nai" or "nahin". Urdu script text often mixes Arabic and Urdu code points
that look identical but are different characters. Both make a model see one
word as many. This module maps those variants to a single form before any
model sees the text.
"""

from __future__ import annotations

import re
import unicodedata

# --- Roman Urdu -------------------------------------------------------------

# Canonical spelling -> common variants seen in Pakistani social media text.
# Ambiguous short forms (for example "b", "me", "he") are left out on purpose
# because they are also English words.
_ROMAN_VARIANTS: dict[str, list[str]] = {
    "nahi": ["nhi", "nai", "nahin", "nahe", "nae", "ni", "nahii"],
    "hai": ["h", "hy", "hay", "hae"],
    "hain": ["hn", "hein", "hen", "hian"],
    "bohat": ["bht", "bohot", "bahut", "buht", "bohut", "bhot", "bohatt", "bohtt"],
    "acha": ["accha", "achha", "achaa", "acchaa"],
    "kya": ["kia", "kyaa"],
    "kyun": ["kyon", "kiun", "kyu", "kyn", "kiyun"],
    "mujhe": ["mujhy", "mjhe", "mjy", "mujhay", "mjhy", "mujy"],
    "theek": ["thik", "thek", "theak", "theik"],
    "shukriya": ["shukria", "shukriyaa", "shukrya"],
    "kar": ["kr"],
    "raha": ["rha"],
    "rahi": ["rhi"],
    "rahe": ["rhe"],
    "bhi": ["bi", "bhe"],
    "ke": ["k"],
    "sath": ["saath", "sth"],
    "yaar": ["yar", "yr"],
    "please": ["plz", "pls", "plzz", "plx"],
    "thanks": ["thnx", "thanx", "thx", "thnks"],
    "bekar": ["bekaar", "baikar"],
    "zabardast": ["zbrdst", "zabardust", "zbrdast"],
    "wala": ["wla", "waala"],
    "abhi": ["abi", "abhe"],
    "kuch": ["kch", "kuchh", "kuj"],
    "sab": ["sb"],
    "kab": ["kb"],
    "delivery": ["dilivery", "delivry", "dlivery"],
}
_ROMAN_MAP: dict[str, str] = {
    variant: canonical
    for canonical, variants in _ROMAN_VARIANTS.items()
    for variant in variants
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_REPEAT_RE = re.compile(r"(\D)\1{2,}")  # 3+ repeats of one non-digit ("2000" stays)
_LATIN_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
_SPACE_RE = re.compile(r"\s+")

# --- Urdu script ------------------------------------------------------------

# Arabic code points that render like Urdu letters -> the Urdu code point.
_URDU_CHAR_MAP = str.maketrans(
    {
        "ك": "ک",  # Arabic kaf -> Urdu keheh
        "ي": "ی",  # Arabic yeh -> Farsi/Urdu yeh
        "ى": "ی",  # Alef maksura -> Urdu yeh
        "ه": "ہ",  # Arabic heh -> Urdu heh goal
        "ـ": None,  # Tatweel (decorative stretch)
        # Arabic-Indic and Urdu digits -> ASCII digits
        **{chr(0x0660 + d): str(d) for d in range(10)},
        **{chr(0x06F0 + d): str(d) for d in range(10)},
    }
)
_URDU_DIACRITICS_RE = re.compile(r"[ً-ْٰ]")
_URDU_STOP_REPEAT_RE = re.compile(r"۔{2,}")  # "۔۔۔۔" -> "۔"
_ARABIC_BLOCK_RE = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")


def detect_script(text: str) -> str:
    """Return "urdu", "latin" or "mixed" based on the letters in the text."""
    urdu = len(_ARABIC_BLOCK_RE.findall(text))
    latin = len(_LATIN_LETTER_RE.findall(text))
    total = urdu + latin
    if total == 0:
        return "latin"
    urdu_share = urdu / total
    if urdu_share >= 0.8:
        return "urdu"
    if urdu_share <= 0.2:
        return "latin"
    return "mixed"


def _normalize_roman_word(match: re.Match[str]) -> str:
    word = match.group(0)
    return _ROMAN_MAP.get(word, word)


def normalize_text(text: str) -> str:
    """Normalize one piece of Urdu, Roman Urdu, English or mixed text."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _URL_RE.sub(" <url> ", text)
    text = _MENTION_RE.sub(" <user> ", text)

    # Urdu script clean-up (safe to run on any text)
    text = text.translate(_URDU_CHAR_MAP)
    text = _URDU_DIACRITICS_RE.sub("", text)
    text = _URDU_STOP_REPEAT_RE.sub("۔", text)

    # Latin clean-up: lowercase, squeeze "bohattt" -> "bohatt", fix spellings
    text = text.lower()
    text = _REPEAT_RE.sub(r"\1\1", text)
    text = _LATIN_WORD_RE.sub(_normalize_roman_word, text)

    return _SPACE_RE.sub(" ", text).strip()
